
# Technical Decisions

This document records important technical decisions made during the development of the project, including their rationale.

## DEC-001: Programming Language and Environment

**Date:** 2026-12-18

**Decision:** Use Python 3.12 with a dedicated Conda environment.

**Rationale:** Provides an isolated development environment and follows the Python version requirements specified in the capstone instructions.

## DEC-002: Synthetic Data Generation

**Date:** 2026-12-18

**Decision:** Preserve the official synthetic data generator without modification and commit all generated datasets.

**Rationale:** Ensures compliance with the capstone requirements and reproducibility of the original dataset.

## DEC-003: Dependency Management

**Date:** 2026-12-18

**Decision:** Maintain explicitly pinned dependency versions in requirements.txt.

**Rationale:** Reduces dependency-related inconsistencies when reproducing the project.

## DEC-004: Repository Structure

**Date:** 2026-12-18

**Decision:** Follow the repository structure prescribed in the official capstone instructions.

**Rationale:** Maintains compliance and makes individual project components easier to locate and evaluate.

## DEC-005: Random Seed Policy

**Date:** 2026-12-18

**Decision:** Retain seed 2026 for the original data generator and use seed 42 for randomised project implementation and modelling operations.

**Rationale:** Follows the prescribed reproducibility requirements.

## DEC-006: Data Leakage Prevention

**Date:** 2026-12-18

**Decision:** Split the cleaned orders dataset before calculating data-dependent preprocessing statistics. Use training data for preprocessing parameter estimation and model selection.

**Rationale:** Prevents information leakage from the held-out test dataset and supports valid model evaluation.
