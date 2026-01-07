import numpy as np
import math


def exp_r3(lam: float = 1.0):
    """
    Genereaza o variabila exponentiala Exp(lambda) folosind a treia teorema de respingere.

    :param lam: rata λ > 0 a distributiei exponentiale (λ = 1 / media teoretica).
    :return: o valoare pseudo-aleatoare de tip float cu distributie Exp(lambda).
    """
    if lam <= 0:
        raise ValueError("Parametrul lam trebuie sa aiba valoare pozitiva.")

    N = 0  # numarul de subsiruri descendente respinse
    while True:
        # se genereaza U0, U1 ~ U(0,1) independente
        U0 = np.random.uniform()
        U_star = U0
        K = 1  # lungimea subsirului descendent curent

        # se construieste subsirul descendent
        while True:
            U1 = np.random.uniform()
            if U0 >= U1:
                K += 1
                U0 = U1
            else:
                break

        # daca lungimea subsirului e impara, acceptam
        if K % 2 == 1:
            X = N + U_star  # Exp(1)
            return X / lam  # Y = X / lam => Exp(lam)
        else:
            # altfel respingem subsirul si crestem N
            N += 1


def poisson1(lam: float):
    """
    Genereaza o variabila aleatoare cu distributie Poisson(λ) folosind metoda produsului de variabile uniforme.

    :param lam: parametrul λ > 0 al distributiei Poisson.
    :return: o valoare intreaga (int) generata aleator, cu distributie aproximativ Poisson(λ).
    """
    if lam <= 0:
        raise ValueError("Parametrul lam trebuie sa aiba valoare pozitiva.")

    i = 0
    P = 1
    a = math.exp(-lam)
    while P >= a:
        i += 1
        P *= np.random.uniform()
    return i - 1


def bernoulli(p: float):
    """
    Genereaza o variabila aleatoare Bernoulli.

    :param p: probabilitatea de succes, trebuie sa fie in intervalul [0, 1].
    :return: 1 cu probabilitatea p (succes) si 0 cu probabilitatea 1 - p (esec).
    """
    if not (0 <= p <= 1):
        raise ValueError("p trebuie sa fie in intervalul [0,1]")
    u = np.random.uniform(0, 1)
    return 1 if u < p else 0


def binom1(n: int, p: float):
    """
    Genereaza o variabila aleatoare binomiala folosind o suma a n variabile Bernoulli independente.

    :param n: numarul de incercari (n >= 0).
    :param p: probabilitatea de succes la fiecare incercare (p in [0, 1]).
    :return: o valoare intreaga (int) cu distributie binomiala
    """
    if n < 0:
        raise ValueError("Parametrul n trebuie sa fie mai mare sau egal cu zero.")
    if not (0 <= p <= 1):
        raise ValueError("Parametrul p trebuie sa fie in intervalul [0,1]")
    return sum(bernoulli(p) for _ in range(n))


def poisson2(lam: float, p: float = 0.01):
    """
    Genereaza o variabila aleatoare cu distributie aproximativ Poisson(λ) folosind o distributie binomiala.

    :param lam: parametrul λ > 0 al distributiei Poisson.
    :param p: parametrul 0 < p < 1 al distributiei binomiale cu parametrii (n, p) astfel incat n · p ≈ λ si p este cat mai aproape de zero.
    :return: o valoare intreaga (int) generata aleator, cu distributie aproximativ Poisson(λ).
    """
    if lam <= 0:
        raise ValueError("Parametrul lam trebuie sa aiba valoare pozitiva.")
    if not (0 < p < 1):
        raise ValueError("Parametrul p trebuie sa fie in (0,1).")
    n = round(lam / p)
    return binom1(n, p)


def poisson2_optimized(lam: float, p: float = 0.01, size=None):
    """
    Genereaza valori cu distributie aproximativ Poisson(λ) folosind distributia Binom(n, p), cu n · p ≈ λ si p mic.

    Implementarea foloseste direct np.random.binomial, care este mult mai eficient decat o suma de n variabile Bernoulli in bucla.

    :param lam: parametrul λ > 0 al distributiei Poisson.
    :param p: probabilitatea p in (0, 1), aleasa astfel incat n = λ / p sa fie suficient de mare, iar p suficient de mic pentru aproximarea Poisson. Valoare implicita: 0.01.
    :param size: numarul de valori generate (None => o singura valoare).
    :return: o valoare int (daca size=None) sau un array NumPy de int, cu distributie aproximativ Poisson(λ).
    """
    if lam <= 0:
        raise ValueError("Parametrul lam trebuie sa aiba valoare pozitiva.")
    if not (0 < p < 1):
        raise ValueError("Parametrul p trebuie sa fie in (0,1).")
    n = round(lam / p)
    return np.random.default_rng().binomial(n=n, p=p, size=size)


def calculate_statistics(data):
    """
        Calculeaza media si dispersia de selectie pentru un esantion numeric.

        :param data: colectie de valori numerice (lista, tuplu, np.ndarray etc.).
        :return:    tuplu (mean, var) cu media si dispersia esantionului.
        """
    arr = np.asarray(data, dtype=float)
    if arr.size == 0:
        raise ValueError("Colectia de date este goala; nu se poate calcula statistica.")
    mean = float(np.mean(arr))
    var = float(np.var(arr, ddof=1))
    return mean, var


def validate_generator(data, theoretical_mean: float, theoretical_var: float, label: str):
    """
    Valideaza un generator comparand media si dispersia empirica (calculate din data) cu valorile teoretice.

    :param data:             colectie de valori numerice generate de algoritm.
    :param theoretical_mean: media teoretica a distributiei.
    :param theoretical_var:  dispersia teoretica a distributiei.
    :param label:            eticheta folosita in mesaj (ex. numele metodei).
    :return:                 None (rezultatele sunt afisate la consola).
    """
    mean_emp, var_emp = calculate_statistics(data)

    print(f"--- Validare {label} ---")
    print(f"Media:     Empirica = {mean_emp:.4f} | Teoretica = {theoretical_mean:.4f}")
    print(f"Dispersia: Empirica = {var_emp:.4f} | Teoretica = {theoretical_var:.4f}\n")


# ---------------- Main ----------------
if __name__ == "__main__":
    n_samples = 200_000

    # Exp(λ)
    lam_exp = 1  # valoarea parametrului lambda pentru Exp(λ)
    exp_data = [exp_r3(lam_exp) for _ in range(n_samples)]
    media_teor_exp = 1.0 / lam_exp  # media teoretica a Exp(λ)
    var_teor_exp = 1.0 / (lam_exp ** 2)  # dispersia teoretica a Exp(λ)
    validate_generator(exp_data, media_teor_exp, var_teor_exp, "Vallidare Exp(1)")

    # Poisson
    lam_poi = 4.0
    poi1 = [poisson1(lam_poi) for _ in range(n_samples)]
    validate_generator(poi1, lam_poi, lam_poi, "Validare Poisson - Metoda 1")

    p = 0.001
    poi2_opt = [poisson2_optimized(lam_poi, p) for _ in range(n_samples)]
    validate_generator(poi2_opt, lam_poi, lam_poi, "Validare Poisson - Metoda 2 optimizata")

    n_samples = 2000
    poi2 = [poisson2(lam_poi, p) for _ in range(n_samples)]
    validate_generator(poi2, lam_poi, lam_poi, "Validare Poisson - Metoda 2")
