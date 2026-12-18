from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import sympy as sp
from scipy.integrate import solve_ivp

from ..coupling import LawEvidenceLink, PhysicalLawSpec, PhysicalProcessSpec, SharedParameterSpec, summarize_process_candidate
from ..tasks import DiscoveryTask, TaskFactory


@dataclass
class PDEBenchmarkAdapter:
    name: str = "pde_benchmark"
    dataset: str = "burgers"
    n_samples: int = 240
    noise: float = 0.0
    sample_ratio: float = 1.0
    changing_coefficient: bool = False
    difficulty: str = "challenge"
    distractor_count: int = 6
    derivative_noise: float = 0.01
    sample_bias: float = 0.65
    alias_strength: float = 0.35
    evidence_mode: str = "full_rhs"

    def prepare(self, data: pd.DataFrame | None, generate_demo: bool = False, seed: int = 42) -> dict[str, Any]:
        if data is None:
            if not generate_demo:
                raise ValueError("pde_benchmark requires data or --generate-demo")
            data = self.generate_demo(seed=seed)
        observations = self._standardize(data)
        return {"observations": observations}

    def build_tasks(self, prepared: dict[str, Any]) -> list[DiscoveryTask]:
        return self._build_tasks_for_window(prepared, None)

    def build_task_windows(self, prepared: dict[str, Any]) -> list[list[DiscoveryTask]]:
        observations = prepared["observations"]
        windows: list[list[DiscoveryTask]] = []
        for window_id in sorted(observations["window_id"].dropna().unique()):
            tasks = self._build_tasks_for_window(prepared, int(window_id))
            if tasks:
                windows.append(tasks)
        return windows

    def build_physical_processes(self, prepared: dict[str, Any], tasks: list[DiscoveryTask]) -> list[PhysicalProcessSpec]:
        task_names = {task.name for task in tasks}
        window_id = tasks[0].window_id if tasks else 0
        laws: list[PhysicalLawSpec] = []
        if self.dataset == "burgers":
            if "burgers_convection_term" in task_names:
                links = [LawEvidenceLink("convection_strength", "burgers_convection_term", self._extract_convection_strength, role="core")]
                if "full_pde_validation" in task_names:
                    links.append(LawEvidenceLink("convection_strength", "full_pde_validation", self._extract_convection_strength_from_full_pde, role="validation", weight=0.25))
                laws.append(
                    PhysicalLawSpec(
                        "pde_convection_law",
                        "Burgers nonlinear convection law",
                        "nonlinear_convection",
                        {"convection_strength": SharedParameterSpec("convection_strength", lower=0.0, scale=1.0)},
                        links,
                        window_id=window_id,
                    )
                )
            if "burgers_diffusion_term" in task_names:
                links = [LawEvidenceLink("viscosity", "burgers_diffusion_term", self._extract_viscosity, role="core")]
                if "full_pde_validation" in task_names:
                    links.append(LawEvidenceLink("viscosity", "full_pde_validation", self._extract_viscosity_from_full_pde, role="validation", weight=0.25))
                laws.append(
                    PhysicalLawSpec(
                        "pde_diffusion_law",
                        "Burgers diffusion law",
                        "diffusion",
                        {"viscosity": SharedParameterSpec("viscosity", lower=0.0, scale=self._estimate_scale(prepared, window_id, "u_t"))},
                        links,
                        window_id=window_id,
                    )
                )
        elif self.dataset == "kdv":
            if "kdv_nonlinear_advection_term" in task_names:
                links = [LawEvidenceLink("advection_strength", "kdv_nonlinear_advection_term", self._extract_kdv_advection_strength, role="core")]
                if "full_pde_validation" in task_names:
                    links.append(LawEvidenceLink("advection_strength", "full_pde_validation", self._extract_kdv_advection_strength_from_full_pde, role="validation", weight=0.25))
                laws.append(
                    PhysicalLawSpec(
                        "pde_nonlinear_advection_law",
                        "KdV nonlinear advection law",
                        "nonlinear_advection",
                        {"advection_strength": SharedParameterSpec("advection_strength", lower=0.0, scale=6.0)},
                        links,
                        window_id=window_id,
                    )
                )
            if "kdv_dispersion_term" in task_names:
                links = [LawEvidenceLink("dispersion_strength", "kdv_dispersion_term", self._extract_dispersion_strength, role="core")]
                if "full_pde_validation" in task_names:
                    links.append(LawEvidenceLink("dispersion_strength", "full_pde_validation", self._extract_dispersion_strength_from_full_pde, role="validation", weight=0.25))
                laws.append(
                    PhysicalLawSpec(
                        "pde_dispersion_law",
                        "KdV dispersion law",
                        "dispersion",
                        {"dispersion_strength": SharedParameterSpec("dispersion_strength", lower=0.0, scale=1.0)},
                        links,
                        window_id=window_id,
                    )
                )
        if not laws:
            return []
        return [PhysicalProcessSpec(f"{self.dataset}_pde_process", f"{self.dataset} PDE physical process", laws, window_id=window_id)]

    def interpret(self, report, prepared: dict[str, Any]) -> dict[str, Any]:
        process_key = self._process_key_from_report(report)
        process_candidate = report.best_by_process.get(process_key) if process_key else None
        if process_candidate is None:
            return {"scenario": self.name, "dataset": self.dataset, "fallback": "no_physical_process_candidate"}
        parameters: dict[str, Any] = {"source": "physical_process_ecology", "process_key": process_candidate.metadata.get("process_key")}
        for law_candidate in process_candidate.laws.values():
            parameters.update(law_candidate.shared_parameters)
        parameters["process_fitness"] = process_candidate.process_fitness
        parameters["coupling_penalty"] = process_candidate.coupling_penalty
        return {"scenario": self.name, "dataset": self.dataset, "physical_process": summarize_process_candidate(process_candidate), "scenario_parameters": parameters}

    def generate_demo(self, seed: int = 42) -> pd.DataFrame:
        rng = np.random.default_rng(seed)
        n_x = 128          # spatial grid points (power of 2 for FFT)
        x = np.linspace(0.0, 2.0 * np.pi, n_x, endpoint=False)
        dt_window = 0.08   # short enough to avoid shock formation across windows

        # KdV needs larger amplitude so the nonlinear term (u·u_x) is visible
        # relative to the dispersive term (u_xxx) within the short time window.
        ic_amplitude = 4.0 if self.dataset == "kdv" else 1.0
        u0 = self._random_ic(x, rng, amplitude=ic_amplitude)

        frames: list[pd.DataFrame] = []
        u_state = u0.copy()

        n_windows = 6 if self.changing_coefficient else 1
        for w in range(n_windows):
            t_frac = w / max(n_windows - 1, 1)
            if self.dataset == "burgers":
                convection = 1.0 + 1.0 * t_frac      # 1.0 → 2.0
                viscosity  = 0.10 - 0.065 * t_frac    # 0.10 → 0.035
                u_state, df = self._solve_burgers_window(
                    x, u_state, w, dt_window, convection, viscosity, rng
                )
            elif self.dataset == "kdv":
                advection   = 6.0 - 3.0 * t_frac     # 6.0 → 3.0
                dispersion  = 1.0 - 0.5 * t_frac      # 1.0 → 0.5
                u_state, df = self._solve_kdv_window(
                    x, u_state, w, dt_window, advection, dispersion, rng
                )
            else:
                raise ValueError(f"Unsupported PDE dataset: {self.dataset}")
            frames.append(df)

        data = pd.concat(frames, ignore_index=True)
        if self.sample_ratio < 1.0:
            data = self._biased_sample(data, seed)
        return data

    # ------------------------------------------------------------------
    # PDE solvers (spectral method, FFT derivatives)
    # ------------------------------------------------------------------

    def _random_ic(self, x: np.ndarray, rng: np.random.Generator,
                   amplitude: float = 1.0) -> np.ndarray:
        """Random smooth initial condition via low-wavenumber Fourier modes."""
        n = len(x)
        modes = rng.standard_normal(4) + 1j * rng.standard_normal(4)
        u = np.zeros(n)
        for k, c in enumerate(modes, start=1):
            u += (c.real * np.cos(k * x) + c.imag * np.sin(k * x)) / k
        return u / (np.std(u) + 1e-8) * amplitude

    @staticmethod
    def _spectral_derivs(u: np.ndarray, x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute u_x, u_xx, u_xxx via FFT on a uniform periodic grid."""
        n = len(u)
        k = np.fft.rfftfreq(n, d=(x[1] - x[0]) / (2.0 * np.pi))
        u_hat = np.fft.rfft(u)
        u_x   = np.fft.irfft(1j * k       * u_hat, n=n)
        u_xx  = np.fft.irfft(-k**2        * u_hat, n=n)
        u_xxx = np.fft.irfft(-1j * k**3   * u_hat, n=n)
        return u_x, u_xx, u_xxx

    def _solve_burgers_window(
        self,
        x: np.ndarray,
        u0: np.ndarray,
        window_id: int,
        dt: float,
        convection: float,
        viscosity: float,
        rng: np.random.Generator,
    ) -> tuple[np.ndarray, pd.DataFrame]:
        """Integrate Burgers: u_t = -c·u·u_x + ν·u_xx over [0, dt].
        Returns final state and a DataFrame of n_samples snapshot rows."""
        n_x = len(x)

        def rhs(t: float, u: np.ndarray) -> np.ndarray:
            u_x, u_xx, _ = self._spectral_derivs(u, x)
            return -convection * u * u_x + viscosity * u_xx

        t_span = (0.0, dt)
        # sample times spread across the window (excluding t=0 which is previous window's end)
        n_snap = max(4, self.n_samples // 60)
        t_eval = np.linspace(dt / n_snap, dt, n_snap)

        sol = solve_ivp(rhs, t_span, u0, method="RK45", t_eval=t_eval,
                        rtol=1e-6, atol=1e-8, dense_output=False)

        rows = []
        sample_id = 0
        for ti, u_snap in zip(sol.t, sol.y.T):
            u_x, u_xx, u_xxx = self._spectral_derivs(u_snap, x)
            u_t_clean = -convection * u_snap * u_x + viscosity * u_xx
            noise_u_t = rng.normal(0.0, self.noise, n_x) if self.noise > 0 else 0.0
            conv_feat  = u_snap * u_x
            # convection_alias: mixes canonical convection with diffusion term —
            # hard to separate from convection_feature by sparsity alone.
            conv_alias = conv_feat + self.alias_strength * u_xx
            # diffusion_alias: mixes u_xx with u_xxx (not in Burgers dynamics) —
            # u_xxx is decorrelated from u_xx evolution, making alias coefficient
            # systematically unstable across windows (detectable by Layer 2).
            diff_alias = u_xx + self.alias_strength * u_xxx
            sensor_drift = 0.25 * np.sin(0.7 * x + 1.3 * ti)
            base = pd.DataFrame({
                "sample_id":        np.arange(sample_id, sample_id + n_x),
                "window_id":        window_id,
                "x": x, "t": ti,
                "u": u_snap, "u_x": u_x, "u_xx": u_xx,
                "u_t":              u_t_clean + noise_u_t,
                "convection_feature": conv_feat,
                "convection_alias":   conv_alias,
                "diffusion_alias":    diff_alias,
                "u_sq":             u_snap ** 2,
                "u_x_sq":           u_x ** 2,
                "u_u_xx":           u_snap * u_xx,
                "sensor_drift":     sensor_drift,
            })
            rows.append(self._with_distractors(rng, base))
            sample_id += n_x

        final_state = sol.y[:, -1]
        return final_state, pd.concat(rows, ignore_index=True)

    def _solve_kdv_window(
        self,
        x: np.ndarray,
        u0: np.ndarray,
        window_id: int,
        dt: float,
        advection: float,
        dispersion: float,
        rng: np.random.Generator,
    ) -> tuple[np.ndarray, pd.DataFrame]:
        """Integrate KdV: u_t = -a·u·u_x - d·u_xxx over [0, dt]."""
        n_x = len(x)

        def rhs(t: float, u: np.ndarray) -> np.ndarray:
            u_x, _, u_xxx = self._spectral_derivs(u, x)
            return -advection * u * u_x - dispersion * u_xxx

        t_span = (0.0, dt)
        n_snap = max(4, self.n_samples // 60)
        t_eval = np.linspace(dt / n_snap, dt, n_snap)

        sol = solve_ivp(rhs, t_span, u0, method="RK45", t_eval=t_eval,
                        rtol=1e-6, atol=1e-8, dense_output=False)

        rows = []
        sample_id = 0
        for ti, u_snap in zip(sol.t, sol.y.T):
            u_x, u_xx, u_xxx = self._spectral_derivs(u_snap, x)
            u_t_clean = -advection * u_snap * u_x - dispersion * u_xxx
            noise_u_t = rng.normal(0.0, self.noise, n_x) if self.noise > 0 else 0.0
            nl_feat    = u_snap * u_x
            nl_alias   = nl_feat  + self.alias_strength * u_xx
            disp_alias = u_xxx    + self.alias_strength * u_xx
            sensor_drift = 0.25 * np.sin(0.7 * x + 1.3 * ti)
            base = pd.DataFrame({
                "sample_id":        np.arange(sample_id, sample_id + n_x),
                "window_id":        window_id,
                "x": x, "t": ti,
                "u": u_snap, "u_x": u_x, "u_xx": u_xx, "u_xxx": u_xxx,
                "u_t":              u_t_clean + noise_u_t,
                "nonlinear_feature":  nl_feat,
                "nonlinear_alias":    nl_alias,
                "dispersion_alias":   disp_alias,
                "u_sq":             u_snap ** 2,
                "u_x_sq":           u_x ** 2,
                "mixed_derivative_alias": u_x * u_xx,
                "sensor_drift":     sensor_drift,
            })
            rows.append(self._with_distractors(rng, base))
            sample_id += n_x

        final_state = sol.y[:, -1]
        return final_state, pd.concat(rows, ignore_index=True)

    def _with_distractors(self, rng: np.random.Generator, data: pd.DataFrame) -> pd.DataFrame:
        result = data.copy()
        n = len(result)
        # Use only non-canonical, non-derivative columns as distractor sources.
        # u_x, u_xx, u_xxx carry strong canonical signal — distractors built from
        # them are indistinguishable from canonicals by correlation-based methods.
        base_columns = [col for col in ["u", "u_sq", "sensor_drift"] if col in result.columns]
        if len(base_columns) < 2:
            base_columns = [col for col in ["u", "sensor_drift", "u_x"] if col in result.columns]
        for index in range(self.distractor_count):
            left = result[rng.choice(base_columns)].to_numpy(dtype=float)
            right = result[rng.choice(base_columns)].to_numpy(dtype=float)
            result[f"distractor_{index}"] = 0.5 * left + 0.25 * right + rng.normal(0.0, max(self.derivative_noise, 0.01), n)
        return result

    def _biased_sample(self, data: pd.DataFrame, seed: int) -> pd.DataFrame:
        rng = np.random.default_rng(seed)
        gradient = np.abs(data.get("u_x", pd.Series(np.zeros(len(data)))).to_numpy(dtype=float))
        weights = 1.0 / (1.0 + self.sample_bias * gradient)
        weights = weights / weights.sum()
        count = max(1, int(len(data) * self.sample_ratio))
        indexes = rng.choice(np.arange(len(data)), size=count, replace=False, p=weights)
        return data.iloc[indexes].sort_values(["window_id", "sample_id"]).reset_index(drop=True)

    def _standardize(self, data: pd.DataFrame) -> pd.DataFrame:
        result = data.copy()
        if "window_id" not in result.columns:
            result["window_id"] = 0
        result["window_id"] = result["window_id"].astype(int)
        if "sample_id" not in result.columns:
            result["sample_id"] = np.arange(len(result))
        return result.sort_values(["window_id", "sample_id"]).reset_index(drop=True)

    def _build_tasks_for_window(self, prepared: dict[str, Any], window_id: int | None) -> list[DiscoveryTask]:
        factory = TaskFactory()
        data = self._filter_window(prepared["observations"], window_id)
        tasks: list[DiscoveryTask] = []
        if self.dataset == "burgers":
            if {"convection_feature", "convection_alias", "diffusion_alias", "u", "u_x", "u_sq", "sensor_drift", "u_t"}.issubset(data.columns):
                tasks.append(self._static_task(factory, data, "burgers_convection_term", ["convection_feature", "convection_alias", "diffusion_alias", "u", "u_x", "u_sq", "sensor_drift"], "u_t", window_id, "pde_convection_law", "nonlinear_convection", ["convection_strength"]))
            if {"u_xx", "diffusion_alias", "convection_alias", "u", "u_x", "u_u_xx", "sensor_drift", "u_t"}.issubset(data.columns):
                tasks.append(self._static_task(factory, data, "burgers_diffusion_term", ["u_xx", "diffusion_alias", "convection_alias", "u", "u_x", "u_u_xx", "sensor_drift"], "u_t", window_id, "pde_diffusion_law", "diffusion", ["viscosity"]))
            if {"convection_feature", "u_xx", "convection_alias", "diffusion_alias", "sensor_drift", "u_t"}.issubset(data.columns):
                tasks.append(self._static_task(factory, data, "full_pde_validation", ["convection_feature", "u_xx", "convection_alias", "diffusion_alias", "sensor_drift"], "u_t", window_id, "pde_convection_law", "full_pde_validation", ["convection_strength", "viscosity"], role="validation", relation_family="multifeature_rhs_relation", structure_role="full_rhs_validation"))
        elif self.dataset == "kdv":
            if {"nonlinear_feature", "nonlinear_alias", "dispersion_alias", "u", "u_x", "u_sq", "sensor_drift", "u_t"}.issubset(data.columns):
                tasks.append(self._static_task(factory, data, "kdv_nonlinear_advection_term", ["nonlinear_feature", "nonlinear_alias", "dispersion_alias", "u", "u_x", "u_sq", "sensor_drift"], "u_t", window_id, "pde_nonlinear_advection_law", "nonlinear_advection", ["advection_strength"]))
            if {"u_xxx", "dispersion_alias", "nonlinear_alias", "u_x", "u_xx", "mixed_derivative_alias", "sensor_drift", "u_t"}.issubset(data.columns):
                tasks.append(self._static_task(factory, data, "kdv_dispersion_term", ["u_xxx", "dispersion_alias", "nonlinear_alias", "u_x", "u_xx", "mixed_derivative_alias", "sensor_drift"], "u_t", window_id, "pde_dispersion_law", "dispersion", ["dispersion_strength"]))
            if {"nonlinear_feature", "u_xxx", "nonlinear_alias", "dispersion_alias", "sensor_drift", "u_t"}.issubset(data.columns):
                tasks.append(self._static_task(factory, data, "full_pde_validation", ["nonlinear_feature", "u_xxx", "nonlinear_alias", "dispersion_alias", "sensor_drift"], "u_t", window_id, "pde_nonlinear_advection_law", "full_pde_validation", ["advection_strength", "dispersion_strength"], role="validation", relation_family="multifeature_rhs_relation", structure_role="full_rhs_validation"))
        return [task for task in tasks if not task.clean_data().empty]

    def _static_task(
        self,
        factory: TaskFactory,
        data: pd.DataFrame,
        name: str,
        inputs: list[str],
        target: str,
        window_id: int | None,
        law_key: str,
        mechanism: str,
        shared_parameters: list[str],
        role: str = "core",
        relation_family: str = "multifeature_rhs_component_relation",
        structure_role: str = "primary_rhs_component",
        source_structure: str = "pde_feature_library",
    ) -> DiscoveryTask:
        return factory.static_relation(
            name,
            data.dropna(subset=inputs + [target]).copy(),
            inputs,
            target,
            operator_profile="polynomial_simple",
            window_id=window_id,
            population_key=name,
            description=f"discover {name}",
            law_key=law_key,
            evidence_role=role,
            mechanism=mechanism,
            evidence_mode=self.evidence_mode,
            shared_parameters=shared_parameters,
            include_linear_basis=True,
            include_pairwise_basis=False,
            relation_family=relation_family,
            structure_role=structure_role,
            source_structure=source_structure,
        )

    def _filter_window(self, data: pd.DataFrame, window_id: int | None) -> pd.DataFrame:
        if window_id is None:
            return data
        return data[data["window_id"] == window_id].copy()

    def _process_key_from_report(self, report) -> str | None:
        prefix = f"{self.dataset}_pde_process/"
        keys = [key for key in report.best_by_process if key.startswith(prefix)]
        if not keys:
            return None
        return max(keys, key=lambda key: int(report.best_by_process[key].metadata.get("window_id", 0)))

    def _estimate_scale(self, prepared: dict[str, Any], window_id: int | None, column: str) -> float:
        data = self._filter_window(prepared["observations"], window_id)
        if column not in data.columns:
            return 1.0
        values = data[column].replace([np.inf, -np.inf], np.nan).dropna().to_numpy(dtype=float)
        if len(values) == 0:
            return 1.0
        return max(float(np.nanmedian(np.abs(values))), 1.0)

    def _extract_convection_strength(self, candidate, task: DiscoveryTask) -> float | None:
        coefficient = self._linear_coefficient(candidate.expr, sp.Symbol("convection_feature"))
        return None if coefficient is None else -coefficient

    def _extract_convection_strength_from_full_pde(self, candidate, task: DiscoveryTask) -> float | None:
        return self._extract_convection_strength(candidate, task)

    def _extract_viscosity(self, candidate, task: DiscoveryTask) -> float | None:
        return self._linear_coefficient(candidate.expr, sp.Symbol("u_xx"))

    def _extract_viscosity_from_full_pde(self, candidate, task: DiscoveryTask) -> float | None:
        return self._extract_viscosity(candidate, task)

    def _extract_kdv_advection_strength(self, candidate, task: DiscoveryTask) -> float | None:
        coefficient = self._linear_coefficient(candidate.expr, sp.Symbol("nonlinear_feature"))
        return None if coefficient is None else -coefficient

    def _extract_kdv_advection_strength_from_full_pde(self, candidate, task: DiscoveryTask) -> float | None:
        return self._extract_kdv_advection_strength(candidate, task)

    def _extract_dispersion_strength(self, candidate, task: DiscoveryTask) -> float | None:
        coefficient = self._linear_coefficient(candidate.expr, sp.Symbol("u_xxx"))
        return None if coefficient is None else -coefficient

    def _extract_dispersion_strength_from_full_pde(self, candidate, task: DiscoveryTask) -> float | None:
        return self._extract_dispersion_strength(candidate, task)

    def _linear_coefficient(self, expr: sp.Expr, symbol: sp.Symbol) -> float | None:
        try:
            derivative = sp.diff(expr, symbol)
            if symbol in derivative.free_symbols:
                return None
            return float(derivative)
        except Exception:
            return None
