# Quantum_Fourier

 

"""
Discrete Fourier Transform (DFT) 
Fast Fourier Transform (FFT) 

Discrete Fourier Transform (DFT) is a Fourier Transform that computers can perform, 
while the Fast Fourier Transform (FFT) is a method for quickly calculating the Discrete Fourier Transform.

Computers cannot process continuous-time signals. 
Therefore, we sample continuous-time signals to obtain discrete-time signals for further processing. 
To find the frequency spectrum of a discrete non-periodic signal x[n], we can perform a Discrete-Time Fourier Transform (DTFT) on the signal. 
"""



#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Quantum Fourier V1 — spektralna regresija zajedničke raspodele.

KVANTNI DEO
    QFT -> spektralne faze -> inverzna QFT.
    Qiskit izračunava operator koji neposredno određuje predikciju.
    Koriste se kompleksne amplitude, interferencija i Bornovo pravilo.
    Lokalna simulacija. Nema slučajnog merenja niti shot šuma.

    Vremenski registar: 5 kubita, 32 pozicije.
    Pozicije 0..30 sadrže najviše 31 poznato kolo.
    Pozicija 31 je izlaz za predikciju.

    Za opis jednog binarnog para potrebna su još dva kubita ishoda.
    Ekvivalentno potpuno kolo zato ima 7 kubita.
    Za prvi pojedinačni binarni ishod dovoljan je jedan dodatni kubit.

    Radi brzine koristi se tačna grupna kontrakcija izlaznog reda
    Qiskit operatora sa amplitudama ulaza.
    To nije aproksimacija operatora niti klasičan regresor umesto kola.
    Ugrađena provera poredi ovaj račun sa direktnim Statevector izlazom.

KLASIČNI DEO
    Učitavanje i provera CSV fajlova.
    Hronološki izbor parametara.
    Empirijska osnovna raspodela, naučena samo iz trening dela.
    Normalizacija zajedničke raspodele.
    Dinamičko programiranje za tačan maksimum.

MODEL
    B_j = 1 ako je broj j prisutan, inače 0.

    Kvantni model predviđa:
        raspodelu B_1;
        raspodele parova (B_j, B_{j+1}), za j = 1..38.

    Iz parova se računaju uslovni prelazi.
    Zajednička raspodela je binarni Markovljev lanac:

        R(b) = p(b_1) * proizvod_j T_j(b_j, b_{j+1})

    Raspodela kombinacije dobija se uslovljavanjem na tačno 7 brojeva:

        P(b) = R(b) / Z_7, ako sum(b) = 7.

    Z_7 se računa tačno dinamičkim programiranjem.

    Nema klasifikatora.
    Nema normalne pretpostavke.
    Nema matrice W, Ridge sloja ili projekcije amplituda u 7 x 39.
    Nema rangiranja 39 pojedinačnih učestalosti kao završnog dekodera.

OGRANIČENJE MODELA
    Prostorne zavisnosti neposredno povezuju susedne brojeve.
    Model ne opisuje proizvoljne interakcije svih podskupova brojeva.
    Spektralni deo koristi najviše 31 prethodno kolo po ulazu.

    Cela istorija nije zamenjena tim prozorom:
    svi dostupni istorijski prelazi ulaze u završnu procenu
    osnovne raspodele, a hronološki blokovi služe izboru i proveri.

HRONOLOGIJA
    Prvih 70% prelaza: trening.
    Sledećih 15%: validacija i izbor parametara.
    Poslednjih 15%: odvojeni test.

    Za test se osnovna raspodela uči na prvih 85% prelaza.
    Parametri se nakon validacije zaključavaju.
    Tokom testa nema ponovnog podešavanja parametara.

    Ulaz svakog test kola koristi tada poznata prethodna kola.
    Završna osnovna raspodela uči se na svih N - 1 prelaza.

NEXT
    Tačno sedam različitih brojeva od 1 do 39.
    Maksimum zajedničke raspodele uz najviše četiri uzastopna broja.
    Bez zaokruživanja, dopunjavanja i slučajnog generisanja.
    Kombinacija ne mora postojati u istoriji.

    Ograničenje uzastopnih brojeva važi za odluku NEXT.
    Verovatnosna evaluacija obuhvata sve stvarne kombinacije,
    uključujući istorijska kola koja imaju duži uzastopni niz.

PROVERE
    Ugrađene provere izvršavaju se pri pokretanju ovog fajla.
    Njihovo prisustvo ne znači da je fajl ranije izvršen.

OKRUŽENJE
    Python 3.11
    NumPy
    Qiskit 1.4.4
    M1, 16 GB RAM
"""

import hashlib
import random
import re
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import numpy as np

from qiskit import QuantumCircuit
from qiskit.circuit.library import DiagonalGate, QFTGate
from qiskit.quantum_info import Operator, Statevector


random.seed(39)
np.random.seed(39)


 
FILES = (
    Path("/Users/4c/Desktop/GHQ/data/loto7_4732_k97.csv"),
    Path("/Users/4c/Desktop/GHQ/data/loto7_4732_k97_loto_2988.csv"),
    Path("/Users/4c/Desktop/GHQ/data/loto7_4732_k97_loto_plus_1744.csv"),
)



DETAILS = False

NUMBER_COUNT = 39
PICK_COUNT = 7
MAX_CONSECUTIVE = 4

TIME_QUBITS = 5
TIME_SIZE = 2 ** TIME_QUBITS
HISTORY_SIZE = TIME_SIZE - 1
OUTPUT_TIME = TIME_SIZE - 1

TRAIN_FRACTION = 0.70
VALID_END_FRACTION = 0.85
MIN_DRAWS = 100

# Evolucija faza:
# theta(k) = omega(k) + a*cos(omega(k)) + b*cos(2*omega(k))
#
# Linearni član predstavlja pomeraj za jedan vremenski korak.
# Ostali članovi stvaraju spektralnu disperziju i interferenciju.
PHASE_GRID = (
    (0.5, 0.0),
    (0.5, 0.75),
    (1.5, 0.0),
    (1.5, 0.75),
    (3.0, 0.0),
    (3.0, 0.75),
)

# Udeo osnovne raspodele naučene iz trening istorije.
# Nijedna opcija ne isključuje kvantni deo.
BASE_MIX_GRID = (0.05, 0.20, 0.50)


def require(condition, message):
    if not bool(condition):
        raise ValueError(message)


def read_draws(path):
    """CSV bez zaglavlja, tačno sedam celih brojeva po redu."""
    rows = []

    with path.open("r", encoding="utf-8-sig") as handle:
        for line_number, line in enumerate(handle, start=1):
            text = line.strip()

            if not text:
                continue

            fields = re.split(r"[,;\s]+", text)

            require(
                len(fields) == PICK_COUNT,
                f"{path.name}, red {line_number}: očekivano je 7 brojeva.",
            )
            require(
                all(re.fullmatch(r"[+-]?\d+", field) for field in fields),
                f"{path.name}, red {line_number}: neispravan ceo broj.",
            )

            values = tuple(int(field) for field in fields)

            require(
                all(1 <= value <= NUMBER_COUNT for value in values),
                f"{path.name}, red {line_number}: broj van opsega 1–39.",
            )
            require(
                len(set(values)) == PICK_COUNT,
                f"{path.name}, red {line_number}: ponovljen broj.",
            )

            # Menja se samo redosled brojeva unutar jednog kola.
            # Redosled kola ostaje netaknut.
            rows.append(sorted(values))

    require(
        len(rows) >= MIN_DRAWS,
        f"{path.name}: potrebno je najmanje {MIN_DRAWS} kola.",
    )

    return np.asarray(rows, dtype=np.int64)


def binary_data(draws):
    """Pretvara svako kolo u 39 binarnih indikatora."""
    bits = np.zeros((len(draws), NUMBER_COUNT), dtype=np.int8)
    np.put_along_axis(bits, draws - 1, 1, axis=1)

    require(
        np.all(bits.sum(axis=1) == PICK_COUNT),
        "Binarno kodiranje kola nije ispravno.",
    )

    # Kanal 0: B_1.
    # Kanali 1..38: parovi (B_j, B_{j+1}).
    #
    # Kodovi para:
    # 0 = 00, 1 = 01, 2 = 10, 3 = 11.
    codes = np.empty_like(bits)
    codes[:, 0] = bits[:, 0]
    codes[:, 1:] = 2 * bits[:, :-1] + bits[:, 1:]

    one_hot = np.eye(4, dtype=np.float64)[codes]

    return bits, one_hot


@dataclass
class Propagator:
    a: float
    b: float
    circuit: QuantumCircuit
    matrix: np.ndarray

    @property
    def output_row(self):
        return self.matrix[OUTPUT_TIME]


def make_propagator(a, b):
    """Qiskit pravi stvarni operator prediktivnog QFT kola."""
    omega = 2.0 * np.pi * np.arange(TIME_SIZE) / TIME_SIZE
    theta = omega + a * np.cos(omega) + b * np.cos(2.0 * omega)

    circuit = QuantumCircuit(TIME_QUBITS)
    qft = QFTGate(TIME_QUBITS)

    circuit.append(qft, range(TIME_QUBITS))
    circuit.append(
        DiagonalGate(np.exp(1j * theta).tolist()),
        range(TIME_QUBITS),
    )
    circuit.append(qft.inverse(), range(TIME_QUBITS))

    matrix = np.asarray(Operator(circuit).data, dtype=np.complex128)

    require(
        np.allclose(
            matrix.conj().T @ matrix,
            np.eye(TIME_SIZE),
            atol=1e-9,
        ),
        "QFT propagator nije unitaran.",
    )

    return Propagator(
        a=float(a),
        b=float(b),
        circuit=circuit,
        matrix=matrix,
    )


def quantum_distributions(one_hot, propagator):
    """
    Red r koristi samo poznata kola 0..r.

    Za svaki kanal ekvivalentno početno stanje je:

        |psi> = sum_l |vreme_l>|ishod_l> / sqrt(L)

    Na vremenski registar deluje Qiskit propagator.
    Uslovljavanje na izlaznu vremensku poziciju daje:

        q(c) = |sum_l U[31, vreme_l] * 1[ishod_l = c]|^2
               / sum_d |sum_l U[31, vreme_l] * 1[ishod_l = d]|^2

    Faktor 1/sqrt(L) skraćuje se u ovom količniku.

    Ova grupna kontrakcija je tačan račun izlaznih amplituda.
    U njoj se neposredno koristi operator Qiskit kola.
    """
    n = len(one_hot)
    amplitudes = np.zeros(one_hot.shape, dtype=np.complex128)

    for lag in range(min(HISTORY_SIZE, n)):
        coefficient = propagator.output_row[HISTORY_SIZE - 1 - lag]
        amplitudes[lag:] += coefficient * one_hot[:n - lag]

    mass = np.abs(amplitudes) ** 2
    total_mass = mass.sum(axis=-1, keepdims=True)

    history_lengths = np.minimum(
        np.arange(1, n + 1),
        HISTORY_SIZE,
    )

    projection_probability = (
        total_mass[..., 0] / history_lengths[:, None]
    )

    require(
        np.isfinite(mass).all(),
        "Kvantne amplitude sadrže neispravne vrednosti.",
    )
    require(
        np.all(projection_probability > 1e-20),
        "Izlazno kvantno uslovljavanje ima zanemarljivu masu.",
    )
    require(
        np.max(projection_probability) <= 1.0 + 1e-9,
        "Verovatnoća kvantne projekcije prelazi jedan.",
    )

    probability = mass / total_mass

    require(
        np.allclose(probability.sum(axis=-1), 1.0, atol=1e-10),
        "Kvantne raspodele nisu normalizovane.",
    )

    return probability


def fit_base_distribution(target_bits, target_one_hot):
    """
    Osnovna raspodela koristi samo trening ciljeve.

    Jedna dodatna efektivna opservacija ima raspodelu proizvoda
    naučenih marginala. Time se izbegavaju nule za neopažene parove.

    Ne dodaje se uniformna raspodela i ne pretpostavlja se normalnost.
    """
    n = len(target_bits)
    require(n > 0, "Prazan trening skup.")

    marginal = target_bits.mean(axis=0)

    require(
        np.all((marginal > 0.0) & (marginal < 1.0)),
        "Trening mora sadržati prisustvo i odsustvo svakog broja.",
    )

    product_base = np.zeros((NUMBER_COUNT, 4), dtype=np.float64)
    product_base[0, :2] = [1.0 - marginal[0], marginal[0]]

    left = marginal[:-1]
    right = marginal[1:]

    product_base[1:] = np.column_stack(
        (
            (1.0 - left) * (1.0 - right),
            (1.0 - left) * right,
            left * (1.0 - right),
            left * right,
        )
    )

    counts = target_one_hot.sum(axis=0)
    base = (counts + product_base) / (n + 1.0)

    require(
        np.allclose(base.sum(axis=1), 1.0, atol=1e-12),
        "Osnovna raspodela nije normalizovana.",
    )
    require(
        np.all(base[0, :2] > 0.0) and np.all(base[1:] > 0.0),
        "Osnovna raspodela nema potrebnu pozitivnu podršku.",
    )

    return base


def log_potentials(quantum_probability, base, base_mix):
    """
    Kvantna raspodela i naučena osnova određuju lanac.

    Sve izlazne kombinacije dobijaju masu kroz zajednički lanac.
    Ovo nije izbor sedam najvećih marginalnih verovatnoća.
    """
    require(
        0.0 < base_mix < 1.0,
        "Udeo osnove mora ostaviti aktivan kvantni deo.",
    )

    mixed = (
        (1.0 - base_mix) * quantum_probability
        + base_mix * base[None, :, :]
    )

    first = mixed[:, 0, :2]
    first = first / first.sum(axis=1, keepdims=True)

    pairs = mixed[:, 1:, :].reshape(-1, NUMBER_COUNT - 1, 2, 2)
    transitions = pairs / pairs.sum(axis=-1, keepdims=True)

    require(
        np.all(first > 0.0) and np.all(transitions > 0.0),
        "Lanac sadrži nultu ili negativnu verovatnoću.",
    )
    require(
        np.allclose(transitions.sum(axis=-1), 1.0, atol=1e-12),
        "Prelazi lanca nisu normalizovani.",
    )

    return np.log(first), np.log(transitions)


def log_partition(log_first, log_transitions, pick_count):
    """Tačan log Z za sve binarne nizove sa zadatim brojem jedinica."""
    batch = len(log_first)
    n_sites = log_transitions.shape[1] + 1

    require(
        0 <= pick_count <= n_sites,
        "Neispravan broj izabranih elemenata.",
    )

    dp = np.full((batch, pick_count + 1, 2), -np.inf)
    dp[:, 0, 0] = log_first[:, 0]

    if pick_count >= 1:
        dp[:, 1, 1] = log_first[:, 1]

    for edge in range(n_sites - 1):
        transition = log_transitions[:, edge]
        updated = np.full_like(dp, -np.inf)

        updated[:, :, 0] = np.logaddexp(
            dp[:, :, 0] + transition[:, 0, 0][:, None],
            dp[:, :, 1] + transition[:, 1, 0][:, None],
        )

        if pick_count >= 1:
            updated[:, 1:, 1] = np.logaddexp(
                dp[:, :-1, 0] + transition[:, 0, 1][:, None],
                dp[:, :-1, 1] + transition[:, 1, 1][:, None],
            )

        dp = updated

    result = np.logaddexp(
        dp[:, pick_count, 0],
        dp[:, pick_count, 1],
    )

    require(
        np.isfinite(result).all(),
        "Normalizaciona konstanta nije konačna.",
    )

    return result


def log_mass(log_first, log_transitions, bits):
    """Log nenormalizovane mase konkretnih binarnih kombinacija."""
    rows = np.arange(len(bits))
    result = log_first[rows, bits[:, 0]].copy()

    for edge in range(bits.shape[1] - 1):
        result += log_transitions[
            rows,
            edge,
            bits[:, edge],
            bits[:, edge + 1],
        ]

    return result


def negative_log_likelihood(log_first, log_transitions, targets):
    log_z = log_partition(log_first, log_transitions, PICK_COUNT)
    losses = log_z - log_mass(log_first, log_transitions, targets)

    require(
        np.isfinite(losses).all() and np.min(losses) >= -1e-9,
        "Neispravna logaritamska greška zajedničke raspodele.",
    )

    return float(np.mean(losses))


def decode_map(
    log_first,
    log_transitions,
    pick_count=PICK_COUNT,
    max_run=MAX_CONSECUTIVE,
):
    """
    Tačan MAP uz zadati broj jedinica i ograničenje uzastopnog niza.

    Stanje dinamičkog programa:
        broj do sada izabranih brojeva;
        trenutna dužina završnog niza jedinica.

    Dužina 0 znači da je poslednji bit nula.
    """
    batch = len(log_first)
    n_sites = log_transitions.shape[1] + 1

    require(
        0 <= pick_count <= n_sites and 1 <= max_run <= 127,
        "Neispravna ograničenja dekodera.",
    )

    dp = np.full((batch, pick_count + 1, max_run + 1), -np.inf)
    dp[:, 0, 0] = log_first[:, 0]

    if pick_count >= 1:
        dp[:, 1, 1] = log_first[:, 1]

    # Za izlazni bit 0 pamti se najbolja prethodna dužina niza.
    # Za izlazni bit 1 prethodna dužina je određena jednoznačno.
    parent_zero = np.zeros(
        (n_sites, batch, pick_count + 1),
        dtype=np.int8,
    )

    for site in range(1, n_sites):
        transition = log_transitions[:, site - 1]
        candidates_zero = dp.copy()

        candidates_zero[:, :, 0] += transition[:, 0, 0][:, None]
        candidates_zero[:, :, 1:] += transition[:, 1, 0][:, None, None]

        parent_zero[site] = np.argmax(
            candidates_zero,
            axis=2,
        ).astype(np.int8)

        updated = np.full_like(dp, -np.inf)
        updated[:, :, 0] = np.max(candidates_zero, axis=2)

        if pick_count >= 1:
            updated[:, 1:, 1] = (
                dp[:, :-1, 0]
                + transition[:, 0, 1][:, None]
            )

            for run in range(2, max_run + 1):
                updated[:, 1:, run] = (
                    dp[:, :-1, run - 1]
                    + transition[:, 1, 1][:, None]
                )

        dp = updated

    rows = np.arange(batch)
    run = np.argmax(dp[:, pick_count, :], axis=1)
    best_log_mass = dp[rows, pick_count, run]

    require(
        np.isfinite(best_log_mass).all(),
        "Ne postoji dozvoljena kombinacija za zadate uslove.",
    )

    remaining = np.full(batch, pick_count, dtype=np.int64)
    prediction = np.zeros((batch, n_sites), dtype=np.int8)

    for site in range(n_sites - 1, -1, -1):
        bit = (run > 0).astype(np.int8)
        prediction[:, site] = bit

        if site > 0:
            previous_zero = parent_zero[site, rows, remaining]
            run = np.where(bit == 1, run - 1, previous_zero)

        remaining -= bit

    require(
        np.all(remaining == 0),
        "Dekoder nije rekonstruisao zadati broj elemenata.",
    )
    require(
        np.all(prediction.sum(axis=1) == pick_count),
        "Dekoder je izabrao pogrešan broj elemenata.",
    )

    reconstructed_mass = log_mass(
        log_first,
        log_transitions,
        prediction,
    )

    require(
        np.allclose(reconstructed_mass, best_log_mass, atol=1e-9),
        "Rekonstruisana kombinacija nema izračunatu maksimalnu masu.",
    )

    for row in prediction:
        current = 0
        for bit in row:
            current = current + 1 if bit else 0
            require(
                current <= max_run,
                "Dekoder je prekršio ograničenje uzastopnih brojeva.",
            )

    return prediction, best_log_mass


@dataclass
class Metrics:
    count: int
    mean_hits: float
    exact: int
    nll: float


def evaluate(log_first, log_transitions, targets):
    predictions, _ = decode_map(log_first, log_transitions)
    hits = np.sum(predictions * targets, axis=1)

    return Metrics(
        count=len(targets),
        mean_hits=float(np.mean(hits)),
        exact=int(np.sum(np.all(predictions == targets, axis=1))),
        nll=negative_log_likelihood(
            log_first,
            log_transitions,
            targets,
        ),
    )


def print_metrics(label, metrics):
    print(
        f"{label}: pogodaka {metrics.mean_hits:.3f}/7"
        f" | NLL {metrics.nll:.4f}"
        f" | 7/7 {metrics.exact}/{metrics.count}"
    )


def internal_checks():
    """
    Determinističke provere.
    Nema slučajnih test podataka ni pokretanja spoljašnjih programa.
    """
    # Provera smera QFT pomeraja.
    shift = make_propagator(0.0, 0.0)
    expected_shift = np.roll(np.eye(TIME_SIZE), 1, axis=0)

    require(
        np.allclose(shift.matrix, expected_shift, atol=1e-9),
        "QFT konvencija ne daje očekivani pomeraj unapred.",
    )

    # Provera direktnog kvantnog kola naspram grupnog računa.
    propagator = make_propagator(0.5, 0.75)
    categories = np.array([0, 1, 3, 2, 0, 3, 1], dtype=np.int64)
    source = np.eye(4)[categories][:, None, :]

    grouped = quantum_distributions(source, propagator)[-1, 0]

    initial_state = np.zeros(4 * TIME_SIZE, dtype=np.complex128)
    start = HISTORY_SIZE - len(categories)

    for offset, category in enumerate(categories):
        initial_state[category * TIME_SIZE + start + offset] = (
            1.0 / np.sqrt(len(categories))
        )

    direct_state = Statevector(initial_state).evolve(
        propagator.circuit,
        qargs=list(range(TIME_QUBITS)),
    )

    direct_amplitudes = direct_state.data.reshape(4, TIME_SIZE)[
        :, OUTPUT_TIME
    ]
    direct_probability = np.abs(direct_amplitudes) ** 2
    direct_probability /= direct_probability.sum()

    require(
        np.allclose(grouped, direct_probability, atol=1e-9),
        "Grupni račun se razlikuje od direktne Qiskit simulacije.",
    )

    # Budući ulazi ne smeju menjati već izračunate ranije izlaze.
    full = quantum_distributions(source, propagator)
    prefix = quantum_distributions(source[:4], propagator)

    require(
        np.allclose(full[:4], prefix, atol=1e-12),
        "Kvantni ulaz narušava hronologiju.",
    )

    # Provera da spektralni parametri menjaju prediktivne amplitude.
    other = quantum_distributions(
        source,
        make_propagator(1.5, 0.0),
    )
    require(
        np.max(np.abs(full - other)) > 1e-7,
        "Spektralni parametri nemaju uticaj na raspodelu.",
    )

    # Mali nezavisan primer za potpunu enumeraciju.
    n_sites = 8
    pick_count = 3
    max_run = 2

    first = np.array([[0.63, 0.37]], dtype=np.float64)
    transitions = np.empty((1, n_sites - 1, 2, 2))

    for edge in range(n_sites - 1):
        for previous_bit in (0, 1):
            probability_one = 0.12 + 0.07 * edge + 0.09 * previous_bit
            transitions[0, edge, previous_bit] = (
                1.0 - probability_one,
                probability_one,
            )

    log_first = np.log(first)
    log_transitions = np.log(transitions)

    total_mass = 0.0
    best_allowed_mass = -np.inf

    for selected in combinations(range(n_sites), pick_count):
        bits = np.zeros((1, n_sites), dtype=np.int8)
        bits[0, list(selected)] = 1

        value = float(log_mass(log_first, log_transitions, bits)[0])
        total_mass += np.exp(value)

        current = 0
        longest = 0

        for bit in bits[0]:
            current = current + 1 if bit else 0
            longest = max(longest, current)

        if longest <= max_run:
            best_allowed_mass = max(best_allowed_mass, value)

    dp_log_z = float(
        log_partition(log_first, log_transitions, pick_count)[0]
    )

    require(
        np.isclose(np.exp(dp_log_z), total_mass, atol=1e-12),
        "Normalizacija se razlikuje od potpune enumeracije.",
    )
    require(
        np.isclose(total_mass / np.exp(dp_log_z), 1.0, atol=1e-12),
        "Uslovna zajednička raspodela nije normalizovana.",
    )

    _, dp_best = decode_map(
        log_first,
        log_transitions,
        pick_count=pick_count,
        max_run=max_run,
    )

    require(
        np.isclose(dp_best[0], best_allowed_mass, atol=1e-12),
        "MAP dekoder se razlikuje od potpune enumeracije.",
    )

    # Granični slučaj: nijedan izabrani element.
    zero_bits, _ = decode_map(
        log_first,
        log_transitions,
        pick_count=0,
        max_run=max_run,
    )
    require(
        np.all(zero_bits == 0),
        "Granični slučaj praznog izbora nije ispravan.",
    )


def run_file(path, propagators):
    draws = read_draws(path)
    bits, one_hot = binary_data(draws)

    transitions_count = len(draws) - 1
    train_end = int(TRAIN_FRACTION * transitions_count)
    valid_end = int(VALID_END_FRACTION * transitions_count)

    require(
        0 < train_end < valid_end < transitions_count,
        "Neispravna hronološka podela.",
    )

    print()
    print(path.name)

    # Prelaz i:
    # ulaz koristi draws[:i + 1];
    # cilj je draws[i + 1].
    train_base = fit_base_distribution(
        bits[1:train_end + 1],
        one_hot[1:train_end + 1],
    )

    valid_targets = bits[train_end + 1:valid_end + 1]

    best_nll = np.inf
    best_propagator = None
    best_mix = None
    best_quantum = None

    for propagator in propagators:
        # Računanje unapred ne uvodi budućnost:
        # svaki izlazni red koristi samo sopstveni istorijski prefiks.
        quantum = quantum_distributions(one_hot, propagator)

        for base_mix in BASE_MIX_GRID:
            log_first, log_transitions = log_potentials(
                quantum[train_end:valid_end],
                train_base,
                base_mix,
            )

            nll = negative_log_likelihood(
                log_first,
                log_transitions,
                valid_targets,
            )

            # Strogo poređenje obezbeđuje determinističan izbor
            # kada više parametara daje isti rezultat.
            if nll < best_nll - 1e-12:
                best_nll = nll
                best_propagator = propagator
                best_mix = float(base_mix)
                best_quantum = quantum

    require(
        best_quantum is not None,
        "Nije pronađen validan skup parametara.",
    )

    valid_first, valid_transitions = log_potentials(
        best_quantum[train_end:valid_end],
        train_base,
        best_mix,
    )
    validation_metrics = evaluate(
        valid_first,
        valid_transitions,
        valid_targets,
    )

    # Od ovog mesta spektralni parametri i mešavina su zaključani.
    # Test ne učestvuje u njihovom izboru.
    test_base = fit_base_distribution(
        bits[1:valid_end + 1],
        one_hot[1:valid_end + 1],
    )

    test_first, test_transitions = log_potentials(
        best_quantum[valid_end:transitions_count],
        test_base,
        best_mix,
    )
    test_targets = bits[valid_end + 1:]

    test_metrics = evaluate(
        test_first,
        test_transitions,
        test_targets,
    )

    # Završna procena koristi ciljeve svih N - 1 istorijskih prelaza.
    final_targets = bits[1:]
    final_base = fit_base_distribution(
        final_targets,
        one_hot[1:],
    )

    require(
        len(final_targets) == transitions_count,
        "Završna procena nije obuhvatila sve istorijske prelaze.",
    )

    next_first, next_transitions = log_potentials(
        best_quantum[-1:],
        final_base,
        best_mix,
    )

    next_bits, next_log_mass = decode_map(
        next_first,
        next_transitions,
    )
    next_numbers = np.flatnonzero(next_bits[0]) + 1

    require(
        len(next_numbers) == PICK_COUNT,
        "NEXT nema sedam brojeva.",
    )
    require(
        len(np.unique(next_numbers)) == PICK_COUNT,
        "NEXT sadrži duplikate.",
    )

    print_metrics("Validacija", validation_metrics)
    print_metrics("Test", test_metrics)
    print(
        "NEXT:",
        " ".join(f"{int(number):02d}" for number in next_numbers),
    )

    if DETAILS:
        next_log_z = log_partition(
            next_first,
            next_transitions,
            PICK_COUNT,
        )[0]
        next_probability = np.exp(next_log_mass[0] - next_log_z)

        unrestricted_bits, _ = decode_map(
            next_first,
            next_transitions,
            max_run=PICK_COUNT,
        )

        print(
            f"Kola: {len(draws)}"
            f" | Završnih prelaza: {transitions_count}"
        )
        print(
            f"Trening: {train_end}"
            f" | Validacija: {valid_end - train_end}"
            f" | Test: {transitions_count - valid_end}"
        )
        print(
            f"Faze: a={best_propagator.a:g}, b={best_propagator.b:g}"
            f" | Udeo osnove: {best_mix:g}"
        )
        print(f"Masa NEXT unutar modela: {next_probability:.10f}")

        if not np.array_equal(unrestricted_bits, next_bits):
            print(
                "Neograničeni maksimum ima predug uzastopni niz."
            )
            print(
                "NEXT je tačan maksimum uz najviše četiri uzastopna broja."
            )

    return {
        "file": path.name,
        "next": tuple(int(value) for value in next_numbers),
        "history_hash": hashlib.sha256(draws.tobytes()).hexdigest(),
        "potentials": np.concatenate(
            (
                next_first.ravel(),
                next_transitions.ravel(),
            )
        ),
    }


def check_cross_file_results(results):
    groups = {}

    for result in results:
        groups.setdefault(result["next"], []).append(result)

    for group in groups.values():
        if len(group) < 2:
            continue

        print()
        print(
            "Provera istog NEXT:",
            " | ".join(item["file"] for item in group),
        )

        if len({item["history_hash"] for item in group}) == 1:
            print("Učitane istorije su identične.")
        else:
            print("Istorije se razlikuju; modeli su učeni zasebno.")

        reference = group[0]["potentials"]
        same_potentials = all(
            np.allclose(
                reference,
                item["potentials"],
                rtol=0.0,
                atol=1e-12,
            )
            for item in group[1:]
        )

        if same_potentials:
            print(
                "Parametri završnih raspodela su jednaki;"
                " potreban je pregled pri detaljnoj dijagnostici."
            )
        else:
            print(
                "Parametri završnih raspodela se razlikuju;"
                " isti NEXT ostaje nepromenjen."
            )


def main():
    print("Quantum Fourier V1")
    print("QFT fazna evolucija | zajednička raspodela | tačan MAP")
    print("Lokalna simulacija bez slučajnog uzorkovanja")

    internal_checks()

    if DETAILS:
        print("Ugrađene kvantne i matematičke provere: prošle.")

    propagators = [
        make_propagator(a, b)
        for a, b in PHASE_GRID
    ]

    results = []
    failures = []

    for path in FILES:
        try:
            results.append(run_file(path, propagators))
        except Exception as error:
            failures.append(path.name)
            print()
            print(f"GREŠKA — {path.name}")
            print(f"{type(error).__name__}: {error}")

    check_cross_file_results(results)

    if failures:
        print()
        print("Nisu završeni svi CSV fajlovi.")
        raise SystemExit(1)


if __name__ == "__main__":
    main()



"""
Quantum Fourier V1
QFT fazna evolucija | zajednička raspodela | tačan MAP
Lokalna simulacija bez slučajnog uzorkovanja

loto7_4732_k97.csv
Validacija: pogodaka 1.235/7 | NLL 18.2374 | 7/7 0/710
Test: pogodaka 1.285/7 | NLL 18.1782 | 7/7 0/710
NEXT: 02 07 10 14 16 19 24

loto7_4732_k97_loto_2988.csv
Validacija: pogodaka 1.315/7 | NLL 18.2041 | 7/7 0/448
Test: pogodaka 1.301/7 | NLL 18.1919 | 7/7 0/449
NEXT: 08 11 27 28 30 33 36

loto7_4732_k97_loto_plus_1744.csv
Validacija: pogodaka 1.203/7 | NLL 18.3382 | 7/7 0/261
Test: pogodaka 1.229/7 | NLL 18.2450 | 7/7 0/262
NEXT: 02 12 24 31 33 35 36
"""



"""
DFT/FFT: učenje vremenskih oscilacija i njihovih faza iz istorije kola.

DFT pretvara niz u spektralne komponente. 
FFT računa isti rezultat efikasnije. 

- Ispitam da li vremenske komponente ostaju korisne na kasnijim kolima. Veliki spektralni vrh sam po sebi nije dokaz prediktivne vrednosti.
- Sačuvam kompleksne amplitude i faze. Sam intenzitet spektra ne govori gde se nalazim u oscilaciji.
- Učim spektralnu dinamiku kroz istorijske prelaze. Prosta inverzna transformacija samo rekonstruiše ulaz; ne daje automatski NEXT.

Kvantni pravac je QFT, koja deluje na amplitude kvantnog stanja i ima direktnu realizaciju u Qiskitu. 

Amplitudno kodiranje istorijskog signala → QFT → naučena evolucija spektralnih faza → inverzna QFT → prediktivna raspodela. 

V1 zasnivam na QFT propagatoru koji menja spektralne faze istorijskih signala. 
Njegove izlazne amplitude određuju zajedničku raspodelu prisustva brojeva, a dinamičko programiranje bira celu kombinaciju od sedam brojeva.

Vremenski registar ima 32 mesta: do 31 prethodnog kola i jedno mesto za predikciju. 
Svi istorijski prelazi učestvuju u postupku učenja i provere. 
Model mož da predloži i ranije neviđenu kombinaciju.


Konstrukcija sada ima definisanu normalizaciju i tačan izbor maksimuma: 
model uči odnose prisustva susednih brojeva, zatim raspodelu uslovljava na tačno sedam izabranih brojeva. 


Qiskit izračunava operator QFT kola koji se neposredno koristi u predikciji. 
Njegove amplitude obrađuju se grupno radi brzine na M1. 
U kod uključujem proveru da taj grupni račun daje isti rezultat kao direktna Statevector simulacija.


V1 koristi QFT → evoluciju spektralnih faza → inverznu QFT u samoj predikciji. 
Iz izlaznih amplituda formira zajedničku raspodelu, a zatim bira njen dozvoljeni maksimum.

Model obuhvata zavisnosti između prisustva susednih brojeva; 
ne predstavlja sve moguće višestruke zavisnosti. 
Može predložiti novu kombinaciju. 
"""
