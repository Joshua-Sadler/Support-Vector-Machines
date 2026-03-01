# Scalability of Support Vector Machines
Name: Joshua Sadler

This project implements and evaluates linear Support Vector Machines (SVMs).

## Project Structure

- `src/`
  - `linear_svc.py` – Implementation of a soft-margin Linear SVM using hinge loss and L2 regularization.
  - `data_gen.py` – Function for generating linearly separable synthetic datasets.

- `experiments/`
  - `task3_scalability.py` – Measures scalability of the custom LinearSVC implementation.
  - `task4_primal_dual.py` – Compares primal vs dual training using `sklearn.svm.LinearSVC`.

## How to Run

From the project root:

```bash
python -m experiments.task3_scalability
python -m experiments.task4_primal_dual

