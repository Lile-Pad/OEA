import numpy as np
from typing import Tuple, Optional
from abc import ABC, abstractmethod

class TestFunction(ABC):
    def __init__(self):
        self.bounds = None  # ((x_min, x_max), (y_min, y_max))
        self.global_optimum = None  # (x*, y*, f(x*, y*))
        self.name = ""
    
    @abstractmethod
    def __call__(self, x: float, y: float) -> float:
        pass
    
    def evaluate_array(self, X: np.ndarray) -> np.ndarray:
        """Vectorized evaluation for meshgrid inputs"""
        return np.vectorize(self.__call__)(X[..., 0], X[..., 1])


class Rastrigin(TestFunction):
    def __init__(self):
        super().__init__()
        self.name = "Rastrigin"
        self.bounds = ((-5.12, 5.12), (-5.12, 5.12))
        self.global_optimum = (0.0, 0.0, 0.0)
    
    def __call__(self, x: float, y: float) -> float:
        return 20.0 + x**2 + y**2 - 10.0*(np.cos(2*np.pi*x) + np.cos(2*np.pi*y))


class Ackley(TestFunction):
    def __init__(self):
        super().__init__()
        self.name = "Ackley"
        self.bounds = ((-5, 5), (-5, 5))
        self.global_optimum = (0.0, 0.0, 0.0)
    
    def __call__(self, x: float, y: float) -> float:
        term1 = -20.0 * np.exp(-0.2 * np.sqrt(0.5 * (x**2 + y**2)))
        term2 = -np.exp(0.5 * (np.cos(2*np.pi*x) + np.cos(2*np.pi*y)))
        return term1 + term2 + np.e + 20.0


class Sphere(TestFunction):
    """Standard sphere function (paraboloid)"""
    def __init__(self):
        super().__init__()
        self.name = "Sphere"
        self.bounds = ((-10, 10), (-10, 10))
        self.global_optimum = (0.0, 0.0, 0.0)
    
    def __call__(self, x: float, y: float) -> float:
        return x**2 + y**2


class GoldsteinPrice(TestFunction):
    def __init__(self):
        super().__init__()
        self.name = "Goldstein-Price"
        self.bounds = ((-2, 2), (-2, 2))
        self.global_optimum = (0.0, -1.0, 3.0)
    
    def __call__(self, x: float, y: float) -> float:
        part1 = 1 + (x + y + 1)**2 * (19 - 14*x + 3*x**2 - 14*y + 6*x*y + 3*y**2)
        part2 = 30 + (2*x - 3*y)**2 * (18 - 32*x + 12*x**2 + 48*y - 36*x*y + 27*y**2)
        return part1 * part2


class Shaffer(TestFunction):
    """Shaffer function N.2"""
    def __init__(self):
        super().__init__()
        self.name = "Shaffer N.2"
        self.bounds = ((-100, 100), (-100, 100))
        self.global_optimum = (0.0, 0.0, 0.0)
    
    def __call__(self, x: float, y: float) -> float:
        numerator = np.sin(x**2 - y**2)**2 - 0.5
        denominator = (1 + 0.001*(x**2 + y**2))**2
        return 0.5 + numerator / denominator


class Peaks(TestFunction):
    """MATLAB peaks function"""
    def __init__(self):
        super().__init__()
        self.name = "Peaks"
        self.bounds = ((-3, 3), (-3, 3))
        self.global_optimum = (0.228, -1.626, -6.551)  # approximate
    
    def __call__(self, x: float, y: float) -> float:
        term1 = 3 * (1 - x)**2 * np.exp(-x**2 - (y + 1)**2)
        term2 = -10 * (x/5 - x**3 - y**5) * np.exp(-x**2 - y**2)
        term3 = -1/3 * np.exp(-(x + 1)**2 - y**2)
        return term1 + term2 + term3


class CustomSkin(TestFunction):
    """Custom function from the original code"""
    def __init__(self):
        super().__init__()
        self.name = "Custom Skin"
        self.bounds = ((-6, 6), (-6, 6))
        self.global_optimum = (3.070541082164328, 2.8028056112224458, -4.313787122075561)
    
    def __call__(self, x: float, y: float) -> float:
        a1 = 2 * x**2
        a2 = 2 * y**2
        b1 = (np.cos(a1) - 1.1)**2
        c1 = (np.sin(0.5 * x) - 1.2)**2
        d1 = (np.cos(a2) - 1.1)**2
        e1 = (np.sin(0.5 * y) - 1.2)**2
        return b1 + c1 - d1 + e1


class CustomHilly(TestFunction):
    """Custom multi-modal function"""
    def __init__(self):
        super().__init__()
        self.name = "Custom Hilly"
        self.bounds = ((-3, 3), (-3, 3))
        self.global_optimum = (1.320, 1.999, -39.70)  # approximate
    
    def __call__(self, x: float, y: float) -> float:
        base = 20.0 + x**2 + y**2 - 10.0*np.cos(2*np.pi*x) - 10.0*np.cos(2*np.pi*y)
        g1 = -30.0 * np.exp(-((x - 1.0)**2 + y**2) / 0.1)
        g2 = 200.0 * np.exp(-((x + np.pi*0.47)**2 + (y - np.pi*0.2)**2) / 0.1)
        g3 = 100.0 * np.exp(-((x - 0.5)**2 + (y + 0.5)**2) / 0.01)
        g4 = -60.0 * np.exp(-((x - 1.33)**2 + (y - 2.0)**2) / 0.02)
        g5 = -40.0 * np.exp(-((x + 1.3)**2 + (y + 0.2)**2) / 0.5)
        g6 = 60.0 * np.exp(-((x - 1.5)**2 + (y + 1.5)**2) / 0.1)
        return base + g1 + g2 + g3 + g4 + g5 + g6


class CustomForest(TestFunction):
    """Custom complex landscape"""
    def __init__(self):
        super().__init__()
        self.name = "Custom Forest"
        self.bounds = ((-43.5, -39), (-47.35, -40))
        self.global_optimum = (-42.299, -45.996, -0.265)  # approximate
    
    def __call__(self, x: float, y: float) -> float:
        a = np.sin(np.sqrt(abs(x - 1.13) + abs(y - 2.0)))
        b = np.cos(np.sqrt(abs(np.sin(x))) + np.sqrt(abs(np.sin(y - 2.0))))
        f = a + b
        f += 1.01 * np.exp(-((x + 42)**2 + (y + 43.5)**2) / 0.9)
        f += 1.0 * np.exp(-((x + 40.2)**2 + (y + 46)**2) / 0.3)
        result = f**4 - 0.3 * np.exp(-((x + 42.3)**2 + (y + 46.0)**2) / 0.02)
        return result


class CustomMegacity(TestFunction):
    """Custom discrete landscape"""
    def __init__(self):
        super().__init__()
        self.name = "Custom Megacity"
        self.bounds = ((-10, -2), (-10.5, 10))
        self.global_optimum = (-9.5, -7.5, -1.0)  # approximate
    
    def __call__(self, x: float, y: float) -> float:
        a = np.sin(np.sqrt(abs(x - 1.13) + abs(y - 2.0)))
        b = np.cos(np.sqrt(abs(np.sin(x))) + np.sqrt(abs(np.sin(y - 2.0))))
        f = a + b
        result = np.floor(f**4) - np.floor(2 * np.exp(-((x + 9.5)**2 + (y + 7.5)**2) / 0.4))
        return result


def generate_mesh(func: TestFunction, resolution: int = 100) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate meshgrid data for visualization"""
    (x_min, x_max), (y_min, y_max) = func.bounds
    x = np.linspace(x_min, x_max, resolution)
    y = np.linspace(y_min, y_max, resolution)
    X, Y = np.meshgrid(x, y)
    Z = np.zeros_like(X)
    
    for i in range(resolution):
        for j in range(resolution):
            Z[i, j] = func(X[i, j], Y[i, j])
    
    return X, Y, Z


if __name__ == "__main__":
    functions = [
        Rastrigin(),
        Ackley(),
        Sphere(),
        GoldsteinPrice(),
        Shaffer(),
        Peaks(),
        CustomSkin(),
        CustomHilly(),
        CustomForest(),
        CustomMegacity()
    ]
    
    print("Test Functions Overview")
    print("-" * 70)
    for func in functions:
        x_opt, y_opt, f_opt = func.global_optimum
        print(f"\n{func.name}")
        print(f"  Bounds: x ∈ {func.bounds[0]}, y ∈ {func.bounds[1]}")
        print(f"  Global optimum: f({x_opt:.3f}, {y_opt:.3f}) = {f_opt:.6f}")
        print(f"  Test: f({x_opt}, {y_opt}) = {func(x_opt, y_opt):.6f}")
