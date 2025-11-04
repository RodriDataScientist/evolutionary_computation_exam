from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple
import numpy as np
import random as rd
import matplotlib.pyplot as plt

Vector = np.ndarray
Population = np.ndarray
Fitness = float
ObjectiveFn = Callable[[Vector], float]
StopConditionFn = Callable[["DifferentialEvolution"], bool]
CallbackFn = Callable[["DifferentialEvolution", int], None]

@dataclass
class DEParams:
    bounds: List[Tuple[float, float]]
    population_size: int = 40
    max_generations: int = 200
    maximize: bool = False

    # Estrategias (mutación y cruce)
    mutation: str = "rand/1"            # {'rand/1','best/1','current-to-best/1','rand/2','best/2'}
    crossover: str = "bin"              # {'bin','exp'}

    F: float = 0.7
    CR: float = 0.9
    jitter_F: Optional[Tuple[float, float]] = None  # F ~ U[a,b] por trial
    dither_CR: Optional[Tuple[float, float]] = None # CR ~ U[a,b] por trial

    bounds_handling: str = "clip"       # {'clip','resample','reflect'}
    rng_seed: Optional[int] = None
    extra: Dict[str, Any] = field(default_factory=dict)


class DifferentialEvolution:
    # -------------------- Registro de mutación y cruce --------------------
    def _mut_rand_1(self, i:int, F:float) -> Vector:
        idxs = self._shuffled_excluding(i)
        a, b, c = idxs[:3]
        return self.population[a] + F*(self.population[b]-self.population[c])

    def _mut_best_1(self, i:int, F:float) -> Vector:
        b_idx = self.best_idx if self.best_idx is not None else int(np.argmin(self.fitnesses))
        idxs = self._shuffled_excluding(i)
        b, c = idxs[:2]
        return self.population[b_idx] + F*(self.population[b]-self.population[c])

    def _mut_current_to_best_1(self, i:int, F:float) -> Vector:
        b_idx = self.best_idx if self.best_idx is not None else int(np.argmin(self.fitnesses))
        idxs = self._shuffled_excluding(i)
        b, c = idxs[:2]
        x_i = self.population[i]
        return x_i + F*(self.population[b_idx]-x_i) + F*(self.population[b]-self.population[c])

    def _mut_rand_2(self, i:int, F:float) -> Vector:
        idxs = self._shuffled_excluding(i)
        a,b,c,d,e = idxs[:5]
        return (self.population[a] + F*(self.population[b]-self.population[c])
                               + F*(self.population[d]-self.population[e]))

    def _mut_best_2(self, i:int, F:float) -> Vector:
        b_idx = self.best_idx if self.best_idx is not None else int(np.argmin(self.fitnesses))
        idxs = self._shuffled_excluding(i)
        a,b,c,d = idxs[:4]
        return (self.population[b_idx] + F*(self.population[a]-self.population[b])
                                   + F*(self.population[c]-self.population[d]))

    def _cx_bin(self, target:Vector, mutant:Vector, CR:float) -> Vector:
        d = len(target); trial = target.copy()
        R = self.rng.randrange(d)
        mask = np.random.rand(d) < CR; mask[R] = True
        trial[mask] = mutant[mask]
        return trial

    def _cx_exp(self, target:Vector, mutant:Vector, CR:float) -> Vector:
        d = len(target); trial = target.copy()
        start = self.rng.randrange(d); L = 1
        while (self.rng.random() < CR) and (L < d): L += 1
        idxs = [(start+k)%d for k in range(L)]
        trial[idxs] = mutant[idxs]
        return trial

    MUTATION_REGISTRY = {
        "rand/1": _mut_rand_1,
        "best/1": _mut_best_1,
        "current-to-best/1": _mut_current_to_best_1,
        "rand/2": _mut_rand_2,
        "best/2": _mut_best_2,
    }
    CROSSOVER_REGISTRY = {
        "bin": _cx_bin,
        "exp": _cx_exp,
    }

    # -------------------- Core --------------------
    def __init__(self, objective_fn: ObjectiveFn, de_params: DEParams, stop_condition: Optional[StopConditionFn]=None):
        self.objective_fn = objective_fn
        self.params = de_params
        self.stop_condition = stop_condition

        self.rng = rd.Random(self.params.rng_seed)
        np.random.seed(self.params.rng_seed)

        self.dim = len(self.params.bounds)
        self.population: Population = np.empty((0, self.dim))
        self.fitnesses: List[Fitness] = []
        self.best_idx: Optional[int] = None
        self.generation: int = 0
        self.history: List[Dict[str, Any]] = []
        self.evaluations: int = 0
        self._stopped: bool = False
        self.generation_callbacks: List[CallbackFn] = []

        self._check_params()

    def run(self) -> Dict[str, Any]:
        if self.population.size == 0:
            self.initialize_population()
            self.evaluate_population()
            self.record_history()
        while not self._must_stop():
            self.step()
            for cb in self.generation_callbacks:
                cb(self, self.generation)
        x, f = self.get_best()
        return {
            "best_solution": x.copy() if x is not None else None,
            "best_fitness": float(f) if f is not None else None,
            "population": self.population.copy(),
            "fitnesses": np.array(self.fitnesses, float).copy(),
            "history": self.history,
        }

    def step(self) -> None:
        n, d = self.population.shape
        new_pop = self.population.copy()
        new_fit = self.fitnesses.copy()
        for i in range(n):
            trial = self._mutate_and_crossover(i)
            trial = self._handle_bounds(trial)
            f_trial = self._evaluate(trial)
            if self._is_better(f_trial, new_fit[i]):
                new_pop[i] = trial
                new_fit[i] = f_trial
        self.population = new_pop
        self.fitnesses = new_fit
        self.best_idx = int(np.argmin(self.fitnesses)) if not self.params.maximize else int(np.argmax(self.fitnesses))
        self.generation += 1
        self.record_history()

    def stop(self) -> None:
        self._stopped = True

    # -------------------- Init/Eval --------------------
    def initialize_population(self) -> Population:
        lows = np.array([a for a,_ in self.params.bounds], float)
        highs = np.array([b for _,b in self.params.bounds], float)
        self.population = lows + (highs-lows)*np.random.rand(self.params.population_size, self.dim)
        self.fitnesses = [np.inf]*self.params.population_size
        self.best_idx = None
        self.generation = 0
        self.history.clear()
        self.evaluations = 0
        return self.population

    def evaluate_population(self) -> None:
        self.fitnesses = [self._evaluate(x) for x in self.population]
        self.best_idx = int(np.argmin(self.fitnesses)) if not self.params.maximize else int(np.argmax(self.fitnesses))

    def _evaluate(self, x:Vector) -> Fitness:
        self.evaluations += 1
        return float(self.objective_fn(x))

    # -------------------- Operador compuesto --------------------
    def _mutate_and_crossover(self, i:int) -> Vector:
        F = self._sample_F()
        CR = self._sample_CR()

        # Mutación
        mut_fn = self.MUTATION_REGISTRY[self.params.mutation]
        mutant = mut_fn(self, i, F) 

        # Cruce
        cx_fn = self.CROSSOVER_REGISTRY[self.params.crossover]
        target = self.population[i]
        trial = cx_fn(self, target, mutant, CR) 
        return trial

    # -------------------- Utilidades --------------------
    def _shuffled_excluding(self, idx:int) -> List[int]:
        ids = list(range(self.params.population_size)); ids.remove(idx); self.rng.shuffle(ids); return ids

    def _handle_bounds(self, x: Vector) -> Vector:
        lows = np.array([a for a,_ in self.params.bounds], float)
        highs = np.array([b for _,b in self.params.bounds], float)
        if self.params.bounds_handling == "clip":
            return np.clip(x, lows, highs)
        if self.params.bounds_handling == "resample":
            out = x.copy(); bad = (out<lows)|(out>highs)
            out[bad] = lows[bad] + (highs[bad]-lows[bad]) * np.random.rand(np.sum(bad))
            return out
        if self.params.bounds_handling == "reflect":
            out = x.copy()
            for j,(lo,hi) in enumerate(self.params.bounds):
                if out[j] < lo or out[j] > hi:
                    span = hi-lo
                    r = (out[j]-lo) % (2*span)
                    out[j] = lo + (r if r <= span else 2*span - r)
            return out
        raise ValueError("bounds_handling inválido")

    def _is_better(self, f_new: float, f_old: float) -> bool:
        return (f_new < f_old) if not self.params.maximize else (f_new > f_old)

    def _sample_F(self) -> float:
        if self.params.jitter_F: a,b = self.params.jitter_F; return float(self.rng.uniform(a,b))
        return float(self.params.F)

    def _sample_CR(self) -> float:
        if self.params.dither_CR: a,b = self.params.dither_CR; return float(self.rng.uniform(a,b))
        return float(self.params.CR)

    # -------------------- Parada / Historia --------------------
    def _must_stop(self) -> bool:
        if self._stopped: return True
        if self.generation >= self.params.max_generations: return True
        me = self.params.extra.get("max_evaluations")
        if me is not None and self.evaluations >= int(me): return True
        pf = self.params.extra.get("perfect_fitness_score")
        if pf is not None and len(self.fitnesses)>0:
            best = min(self.fitnesses) if not self.params.maximize else max(self.fitnesses)
            if np.isclose(best, float(pf), rtol=1e-9, atol=1e-12): return True
        if self.stop_condition is not None:
            try:
                if self.stop_condition(self): return True
            except Exception as e:
                print(f"[Advertencia] stop_condition: {e}")
        return False

    def get_best(self) -> Tuple[Optional[Vector], Optional[Fitness]]:
        if not self.fitnesses: return None, None
        idx = int(np.argmin(self.fitnesses)) if not self.params.maximize else int(np.argmax(self.fitnesses))
        return self.population[idx], self.fitnesses[idx]

    def record_history(self) -> None:
        if not self.fitnesses: return
        bx, bf = self.get_best()
        self.history.append({
            "generation": self.generation,
            "evaluations": self.evaluations,
            "best_fitness": float(bf),
            "mean_fitness": float(np.mean(self.fitnesses)),
            "median_fitness": float(np.median(self.fitnesses)),
            "std_fitness": float(np.std(self.fitnesses)),
            "min_fitness": float(np.min(self.fitnesses)),
            "max_fitness": float(np.max(self.fitnesses)),
            "best_vector": bx.copy() if bx is not None else None,
        })

    def plot_history(self, title:str="Evolución del fitness (DE)") -> None:
        if not self.history:
            print("No hay historia para graficar."); return
        gens = [h["generation"] for h in self.history]
        best = [h["best_fitness"] for h in self.history]
        mean = [h["mean_fitness"] for h in self.history]
        plt.figure(figsize=(8,5))
        plt.plot(gens, best, label="Mejor", linewidth=2)
        plt.plot(gens, mean, label="Media", linestyle="--")
        plt.xlabel("Generación"); plt.ylabel("Fitness"); plt.title(title)
        plt.grid(True, linestyle="--", alpha=0.6); plt.legend(); 
        plt.tight_layout(); plt.savefig("fitness_evolution"), plt.show()

    # -------------------- Validaciones --------------------
    def _check_params(self) -> None:
        assert self.params.population_size >= 4, "DE requiere n_pop ≥ 4."
        assert len(self.params.bounds) > 0, "Define bounds por dimensión."
        for lo,hi in self.params.bounds:
            assert hi > lo, "Cada bound debe cumplir min < max."
        assert self.params.mutation in self.MUTATION_REGISTRY, f"Estrategia de mutación no soportada: {self.params.mutation}"
        assert self.params.crossover in self.CROSSOVER_REGISTRY, f"Crossover no soportado: {self.params.crossover}"