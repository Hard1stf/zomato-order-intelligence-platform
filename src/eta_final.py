"""Tree-based ETA experiments, final evaluation and model serialization."""

import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    root_mean_squared_error,
    mean_absolute_error,
    r2_score,
)
from sklearn.model_selection import (
    RandomizedSearchCV,
    cross_val_score,
)

from xgboost import XGBRegressor

from src.features import (
    RANDOM_STATE,
    make_model_pipeline,
)

from src.eta_experiments import (
    LOG_COLUMNS,
    EXPERIMENT_LOG_PATH,
    REPORT_PATH,
    SCORING,
    TARGET,
    create_cv,
    get_data_version,
    record_experiment,
    evaluate_validation,
    markdown_table,
)


MODEL_PATH = Path("models/eta_pipeline.joblib")


def run_random_forest(
    train,
    fit_train,
    validation,
    freq_counts,
    rows,
    data_version,
):
    """Evaluate Random Forest and calculate feature importance."""

    print("\nRunning Random Forest...", flush=True)

    params = {
        "model__n_estimators": 100,
        "model__max_depth": 12,
        "model__min_samples_leaf": 8,
        "model__oob_score": True,
    }

    pipeline = make_model_pipeline(
        RandomForestRegressor(
            random_state=RANDOM_STATE,
            bootstrap=True,
            n_jobs=2,
        ),
        freq_counts,
    ).set_params(**params)

    scores = -cross_val_score(
        pipeline,
        train,
        train[TARGET],
        scoring=SCORING,
        cv=create_cv(),
        n_jobs=1,
        error_score="raise",
    )

    pipeline.fit(
        fit_train,
        fit_train[TARGET],
    )

    predictions = pipeline.predict(validation)

    val_rmse = root_mean_squared_error(
        validation[TARGET],
        predictions,
    )

    val_r2 = r2_score(
        validation[TARGET],
        predictions,
    )

    forest = pipeline.named_steps["model"]

    oob_r2 = forest.oob_score_

    record_experiment(
        rows,
        "Random Forest",
        params,
        scores.mean(),
        scores.std(),
        val_rmse,
        data_version,
        "Bounded forest with OOB scoring",
    )

    preprocessor = pipeline.named_steps[
        "preprocessor"
    ]

    feature_names = (
        preprocessor.get_feature_names_out()
    )

    # Transform the validation data using fitted preprocessing.
    transformed_validation = pipeline[:-1].transform(
        validation
    )

    impurity = pd.DataFrame({
        "Feature": feature_names,
        "Importance": forest.feature_importances_,
    }).nlargest(5, "Importance")

    permutation = permutation_importance(
        forest,
        transformed_validation,
        validation[TARGET],
        scoring=SCORING,
        n_repeats=5,
        random_state=RANDOM_STATE,
        n_jobs=1,
    )

    permutation_table = pd.DataFrame({
        "Feature": feature_names,
        "Mean RMSE Increase": permutation.importances_mean,
        "Standard Deviation": permutation.importances_std,
    }).nlargest(5, "Mean RMSE Increase")

    print(f"Random Forest OOB R-squared: {oob_r2:.6f}")
    print(f"Random Forest validation R-squared: {val_r2:.6f}")
    print(f"Random Forest CV RMSE: {scores.mean():.6f}")
    print(f"Random Forest validation RMSE: {val_rmse:.6f}")

    print("\nTop Five Impurity-Based Features")
    print(impurity.to_string(index=False))

    print("\nTop Five Permutation-Based Features")
    print(permutation_table.to_string(index=False))

    return pipeline, {
        "oob_r2": oob_r2,
        "val_r2": val_r2,
        "cv_rmse": scores.mean(),
        "val_rmse": val_rmse,
        "impurity": impurity,
        "permutation": permutation_table,
    }


def run_xgboost_search(
    train,
    fit_train,
    validation,
    freq_counts,
    rows,
    data_version,
):
    """Evaluate twenty XGBoost hyperparameter configurations."""

    print("\nRunning XGBoost randomized search...", flush=True)

    pipeline = make_model_pipeline(
        XGBRegressor(
            objective="reg:squarederror",
            eval_metric="rmse",
            tree_method="hist",
            random_state=RANDOM_STATE,
            n_jobs=2,
            verbosity=0,
        ),
        freq_counts,
    )

    parameter_distributions = {
        "model__n_estimators": [120, 200, 300],
        "model__max_depth": [2, 3, 4, 5],
        "model__learning_rate": [0.03, 0.05, 0.1],
        "model__subsample": [0.8, 1.0],
        "model__colsample_bytree": [0.8, 1.0],
        "model__reg_lambda": [1.0, 5.0, 10.0],
        "model__min_child_weight": [1, 3, 5],
    }

    # Early stopping is deliberately absent during cross-validation.
    search = RandomizedSearchCV(
        estimator=pipeline,
        param_distributions=parameter_distributions,
        n_iter=20,
        scoring=SCORING,
        cv=create_cv(),
        random_state=RANDOM_STATE,
        refit=False,
        n_jobs=1,
        error_score="raise",
    )

    search.fit(
        train,
        train[TARGET],
    )

    results = search.cv_results_

    for index, params in enumerate(results["params"]):

        candidate = clone(
            pipeline
        ).set_params(**params)

        val_rmse = evaluate_validation(
            candidate,
            fit_train,
            validation,
        )

        record_experiment(
            rows,
            "XGBoost",
            params,
            -results["mean_test_score"][index],
            results["std_test_score"][index],
            val_rmse,
            data_version,
            "Randomized search without early stopping",
        )

    print(f"Best XGBoost parameters: {search.best_params_}")

    print(
        f"Best XGBoost CV RMSE: "
        f"{-search.best_score_:.6f}"
    )

    return pipeline, search.best_params_


def run_early_stopping(
    pipeline,
    best_params,
    train,
    fit_train,
    validation,
    rows,
    data_version,
):
    """Demonstrate XGBoost early stopping on the ETA validation split."""

    print("\nRunning XGBoost early stopping...", flush=True)

    configured = clone(
        pipeline
    ).set_params(**best_params)

    # Fit preprocessing only on the development training subset.
    preprocessing = configured[:-1]

    x_train = preprocessing.fit_transform(
        fit_train
    )

    x_validation = preprocessing.transform(
        validation
    )

    model = clone(
        configured.named_steps["model"]
    ).set_params(
        n_estimators=500,
        early_stopping_rounds=25,
    )

    model.fit(
        x_train,
        fit_train[TARGET],
        eval_set=[
            (
                x_validation,
                validation[TARGET],
            ),
        ],
        verbose=False,
    )

    predictions = model.predict(x_validation)

    val_rmse = root_mean_squared_error(
        validation[TARGET],
        predictions,
    )

    best_iteration = int(model.best_iteration)

    # Assess the corresponding fixed tree count separately.
    # No early-stopping estimator is passed into cross-validation.
    fixed_params = {
        **best_params,
        "model__n_estimators": best_iteration + 1,
    }

    fixed_pipeline = clone(
        pipeline
    ).set_params(**fixed_params)

    scores = -cross_val_score(
        fixed_pipeline,
        train,
        train[TARGET],
        scoring=SCORING,
        cv=create_cv(),
        n_jobs=1,
        error_score="raise",
    )

    record_experiment(
        rows,
        "XGBoost Early Stopping Diagnostic",
        fixed_params,
        scores.mean(),
        scores.std(),
        val_rmse,
        data_version,
        (
            "Validation-informed iteration count; "
            "diagnostic only, excluded from final model selection"
        ),
    )

    print(f"Best iteration (zero-based): {best_iteration}")
    print(f"Selected boosting rounds: {best_iteration + 1}")
    print(f"Early-stopping validation RMSE: {val_rmse:.6f}")

    return {
        "best_iteration": best_iteration,
        "rounds": best_iteration + 1,
        "validation_rmse": val_rmse,
        "best_score": float(model.best_score),
        "rounds_trained": model.get_booster().num_boosted_rounds(),
    }


def segment_metrics(actual, predicted):
    """Calculate error statistics for one evaluation segment."""

    actual = np.asarray(actual)
    predicted = np.asarray(predicted)

    residuals = actual - predicted

    return {
        "Orders": len(actual),
        "RMSE": root_mean_squared_error(
            actual,
            predicted,
        ),
        "MAE": mean_absolute_error(
            actual,
            predicted,
        ),
        "Residual Mean": float(residuals.mean()),
        "Residual Std": float(
            residuals.std(ddof=1)
        ) if len(residuals) > 1 else 0.0,
    }


def analyse_residuals(test, predictions):
    """Calculate residual statistics across required test segments."""

    analysis = test[[
        TARGET,
        "city",
        "distance_km",
    ]].copy()

    analysis["prediction"] = predictions

    analysis["distance_band"] = pd.cut(
        analysis["distance_km"],
        bins=[0, 3, 6, np.inf],
        labels=["short", "medium", "long"],
        include_lowest=True,
    )

    city_rows = []

    for city, group in analysis.groupby(
        "city",
        sort=True,
    ):

        city_rows.append({
            "City": city,
            **segment_metrics(
                group[TARGET],
                group["prediction"],
            ),
        })

    distance_rows = []

    for band in ["short", "medium", "long"]:

        group = analysis[
            analysis["distance_band"] == band
        ]

        if not group.empty:

            distance_rows.append({
                "Distance Band": band,
                **segment_metrics(
                    group[TARGET],
                    group["prediction"],
                ),
            })

    missing_distance = analysis[
        analysis["distance_km"].isna()
    ]

    if not missing_distance.empty:

        distance_rows.append({
            "Distance Band": "distance missing",
            **segment_metrics(
                missing_distance[TARGET],
                missing_distance["prediction"],
            ),
        })

    city_table = pd.DataFrame(city_rows)

    distance_table = pd.DataFrame(distance_rows)

    assert city_table["Orders"].sum() == len(test)

    assert distance_table["Orders"].sum() == len(test)

    # Examine known-distance residual spread without mixing missing values.
    known_distance = distance_table[
        distance_table["Distance Band"] != "distance missing"
    ]

    spreads = known_distance[
        "Residual Std"
    ].to_numpy()

    widening = bool(
        len(spreads) == 3
        and np.all(np.diff(spreads) > 0)
    )

    return {
        "overall": segment_metrics(
            analysis[TARGET],
            analysis["prediction"],
        ),
        "city": city_table,
        "distance": distance_table,
        "widening": widening,
    }


def evaluate_final_model(
    winner,
    candidates,
    train,
    test,
    rows,
    data_version,
):
    """Refit the selected model and perform final test evaluation."""

    model_name = winner["model"]

    params = json.loads(
        winner["params_json"]
    )

    pipeline = clone(
        candidates[model_name]
    ).set_params(**params)

    print(f"\nSelected final model: {model_name}")
    print(f"Selected parameters: {params}")

    # Model selection is complete before any test prediction.
    pipeline.fit(
        train,
        train[TARGET],
    )

    predictions = pipeline.predict(test)

    actual = test[TARGET].to_numpy()

    baseline_predictions = np.full(
        len(test),
        train[TARGET].mean(),
    )

    baseline_rmse = root_mean_squared_error(
        actual,
        baseline_predictions,
    )

    rmse = root_mean_squared_error(
        actual,
        predictions,
    )

    mae = mean_absolute_error(
        actual,
        predictions,
    )

    r2 = r2_score(
        actual,
        predictions,
    )

    improvement = (
        1 - rmse / baseline_rmse
    ) * 100

    rows.append({
        "run_id": "FINAL",
        "model": model_name,
        "data_version": data_version,
        "params_json": json.dumps(
            params,
            sort_keys=True,
        ),
        "cv_rmse_mean": winner["cv_rmse_mean"],
        "cv_rmse_std": winner["cv_rmse_std"],
        "val_rmse": winner["val_rmse"],
        "test_rmse": rmse,
        "test_mae": mae,
        "test_r2": r2,
        "notes": "Selected by lowest candidate CV RMSE",
    })

    print(f"Test baseline RMSE: {baseline_rmse:.6f}")
    print(f"Final test RMSE: {rmse:.6f}")
    print(f"Final test MAE: {mae:.6f}")
    print(f"Final test R-squared: {r2:.6f}")
    print(f"Test RMSE improvement: {improvement:.2f}%")

    print(
        f"30% improvement criterion: "
        f"{'PASSED' if improvement >= 30 else 'NOT MET'}"
    )

    residual_analysis = analyse_residuals(
        test,
        predictions,
    )

    print("\nCity-Level Error Analysis")
    print(residual_analysis["city"].to_string(index=False))

    print("\nDistance-Band Error Analysis")
    print(residual_analysis["distance"].to_string(index=False))

    return pipeline, predictions, {
        "name": model_name,
        "params": params,
        "baseline_rmse": baseline_rmse,
        "rmse": rmse,
        "mae": mae,
        "r2": r2,
        "improvement": improvement,
        "residuals": residual_analysis,
    }


def save_and_verify_model(
    pipeline,
    test,
    predictions,
):
    """Save the pipeline and verify its serialized predictions."""

    MODEL_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    joblib.dump(
        pipeline,
        MODEL_PATH,
        compress=3,
    )

    size_bytes = MODEL_PATH.stat().st_size

    size_mb = size_bytes / 1_000_000

    assert size_bytes < 25_000_000, (
        "Model exceeds the permitted 25 MB size."
    )

    file_hash = hashlib.sha256(
        MODEL_PATH.read_bytes()
    ).hexdigest()

    # Load only our locally generated, trusted model artifact.
    restored = joblib.load(MODEL_PATH)

    restored_predictions = restored.predict(
        test.head(5)
    )

    np.testing.assert_allclose(
        restored_predictions,
        predictions[:5],
        atol=1e-6,
        rtol=1e-6,
    )

    print("\nModel Serialization")
    print(f"Model path: {MODEL_PATH}")
    print(f"Model size: {size_mb:.6f} MB")
    print(f"Model SHA-256: {file_hash}")

    print(
        "Reloaded predictions match the original predictions "
        "for five test orders."
    )

    return {
        "size_mb": size_mb,
        "size_bytes": size_bytes,
        "sha256": file_hash,
    }


def write_final_report(
    experiments,
    forest,
    early_stopping,
    final,
    artifact,
):
    """Generate final ETA report sections from actual results."""

    report = REPORT_PATH.read_text(
        encoding="utf-8"
    )

    report = report.split(
        "## 12. Tree-Based Regression",
        1,
    )[0].rstrip()

    # Update earlier status text now that final evaluation is complete.
    report = report.replace(
        "The mandatory test baseline and final test improvement "
        "will be reported after model selection.",
        "The final test baseline and improvement are reported "
        "in Section 14.",
    )

    report = report.replace(
        "Model comparisons, hyperparameter tuning, experiment "
        "tracking, final test evaluation, error analysis and "
        "model serialization remain pending.",
        "ETA regression and evaluation are complete. "
        "Measured results are provided in the following sections.",
    )

    report = report.replace(
        "Tree-based models, randomized tuning and final "
        "test evaluation remain pending.",
        "Tree-based model results and final evaluation "
        "are provided in the following sections.",
    )

    search_results = experiments[
        experiments["model"] == "XGBoost"
    ][[
        "params_json",
        "cv_rmse_mean",
        "cv_rmse_std",
        "val_rmse",
    ]]

    comparison = experiments[
        ~experiments["run_id"].eq("FINAL")
        & ~experiments["model"].eq(
            "XGBoost Early Stopping Diagnostic"
        )
    ]

    best_indices = comparison.groupby(
        "model",
        sort=False,
    )["cv_rmse_mean"].idxmin()

    comparison = comparison.loc[
        best_indices,
        [
            "model",
            "cv_rmse_mean",
            "cv_rmse_std",
            "val_rmse",
        ],
    ].sort_values("cv_rmse_mean")

    residuals = final["residuals"]

    overall_table = pd.DataFrame([
        residuals["overall"]
    ])

    worst_city = residuals["city"].loc[
        residuals["city"]["RMSE"].idxmax()
    ]

    worst_distance = residuals["distance"].loc[
        residuals["distance"]["RMSE"].idxmax()
    ]

    # Interpret the measured residual-spread pattern.
    if residuals["widening"]:

        spread_interpretation = (
            "Residual standard deviation increases across the "
            "short, medium and long known-distance bands. "
            "Longer journeys therefore require greater ETA "
            "uncertainty allowances."
        )

    else:

        spread_interpretation = (
            "Residual standard deviation does not increase "
            "monotonically across the three known-distance bands. "
            "ETA uncertainty should be assessed using measured "
            "segment-specific errors rather than assuming that "
            "every longer journey is less predictable."
        )

    criterion = (
        "PASSED"
        if final["improvement"] >= 30
        else "NOT MET"
    )

    sections = [
        "## 12. Tree-Based Regression",
        "",
        "### Random Forest",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| OOB R-squared | {forest['oob_r2']:.6f} |",
        f"| Validation R-squared | {forest['val_r2']:.6f} |",
        f"| CV RMSE | {forest['cv_rmse']:.6f} |",
        f"| Validation RMSE | {forest['val_rmse']:.6f} |",
        "",
        "OOB scoring evaluates tree predictions on observations "
        "excluded from the respective bootstrap samples. "
        "Validation scoring uses the separate ETA validation set.",
        "",
        "### Impurity-Based Feature Importance",
        "",
        markdown_table(forest["impurity"]),
        "",
        "### Permutation-Based Feature Importance",
        "",
        markdown_table(forest["permutation"]),
        "",
        "Impurity-based importance measures reductions in "
        "training split impurity, whereas permutation importance "
        "measures validation performance degradation after "
        "shuffling a feature. Correlated features and differences "
        "in available split points may produce different rankings.",
        "",
        "### XGBoost Randomized Search",
        "",
        "Twenty configurations were evaluated using the same "
        "five-fold cross-validation and ETA validation protocol.",
        "",
        markdown_table(search_results),
        "",
        "### XGBoost Early Stopping",
        "",
        f"- Best iteration (zero-based): "
        f"{early_stopping['best_iteration']}",
        f"- Selected boosting rounds: "
        f"{early_stopping['rounds']}",
        f"- Actual rounds trained: "
        f"{early_stopping['rounds_trained']}",
        f"- Validation RMSE: "
        f"{early_stopping['validation_rmse']:.6f}",
        "",
        "Early stopping used preprocessing fitted on the "
        "development training subset and the fixed ETA validation "
        "set. It was not enabled during cross-validation.",
        "",
        "The separate diagnostic log entry reports cross-validation "
        "at the validation-informed fixed tree count. It is excluded "
        "from final model selection.",
        "",
        "## 13. Final Model Selection",
        "",
        markdown_table(comparison),
        "",
        f"Selected model: {final['name']}",
        "",
        f"Selected parameters: {json.dumps(final['params'])}",
        "",
        "The final model was selected by the lowest mean "
        "cross-validated RMSE among the candidate configurations, "
        "then refitted on the complete original training dataset.",
        "",
        "## 14. Final Test Evaluation",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| Training-mean baseline RMSE | "
        f"{final['baseline_rmse']:.6f} |",
        f"| Final model RMSE | {final['rmse']:.6f} |",
        f"| Final model MAE | {final['mae']:.6f} |",
        f"| Final model R-squared | {final['r2']:.6f} |",
        f"| RMSE reduction | {final['improvement']:.2f}% |",
        f"| Required improvement | 30% |",
        f"| Success criterion | {criterion} |",
        "",
        f"On average, the selected model's absolute ETA error "
        f"is {final['mae']:.2f} minutes on the held-out test set.",
        "",
        "RMSE penalizes larger errors more heavily than MAE.",
        "",
        "## 15. Residual and Segment Analysis",
        "",
        "Residual = actual delivery time minus predicted delivery time.",
        "",
        "### Overall Residual Statistics",
        "",
        markdown_table(overall_table),
        "",
        "### Error Analysis by City",
        "",
        markdown_table(residuals["city"]),
        "",
        "### Error Analysis by Distance Band",
        "",
        "Short: up to 3 km; medium: above 3 and up to 6 km; "
        "long: above 6 km. Missing distances are reported separately.",
        "",
        markdown_table(residuals["distance"]),
        "",
        spread_interpretation,
        "",
        "### Model Limitations",
        "",
        f"The highest city-level RMSE occurs in "
        f"{worst_city['City']} "
        f"({worst_city['RMSE']:.4f} minutes), while the "
        f"highest distance-segment RMSE occurs in "
        f"{worst_distance['Distance Band']} "
        f"({worst_distance['RMSE']:.4f} minutes).",
        "",
        "The model was evaluated using synthetic data; "
        "performance cannot be assumed to generalize to real "
        "delivery operations or unexpected distribution changes.",
        "",
        "Prediction quality also depends on the availability "
        "and accuracy of preparation-time estimates, current "
        "rider workload and restaurant reference data.",
        "",
        "## 16. Model Serialization and Verification",
        "",
        f"- Model artifact: {MODEL_PATH.as_posix()}",
        f"- Model size: {artifact['size_mb']:.6f} MB",
        f"- Model size in bytes: {artifact['size_bytes']:,}",
        f"- SHA-256: {artifact['sha256']}",
        "- Size below 25 MB: PASSED",
        "- Reload prediction agreement for five test orders: PASSED",
        "",
        "The serialized model contains the shared feature "
        "engineering function, fitted preprocessing and estimator.",
        "",
        "Never load a joblib model from an untrusted source, "
        "because deserialization can execute arbitrary code.",
        "",
        "## 17. Experiment Tracking Verification",
        "",
        f"- Total records: {len(experiments)}",
        f"- Training data SHA-256: {get_data_version()}",
        "- Unique FINAL record: PASSED",
        "- Test metrics restricted to FINAL: PASSED",
        "- Shared dataset version: PASSED",
    ]

    REPORT_PATH.write_text(
        report + "\n\n" + "\n".join(sections) + "\n",
        encoding="utf-8",
    )


def complete_eta_stage(
    train,
    test,
    fit_train,
    validation,
    freq_counts,
    classical_experiments,
    classical_pipelines,
):
    """Evaluate tree ensembles, select the ETA model and save the fitted pipeline."""

    rows = classical_experiments.to_dict(
        orient="records"
    )

    data_version = get_data_version()

    candidates = dict(classical_pipelines)

    forest_pipeline, forest_results = run_random_forest(
        train,
        fit_train,
        validation,
        freq_counts,
        rows,
        data_version,
    )

    candidates["Random Forest"] = forest_pipeline

    xgb_pipeline, best_xgb_params = run_xgboost_search(
        train,
        fit_train,
        validation,
        freq_counts,
        rows,
        data_version,
    )

    candidates["XGBoost"] = xgb_pipeline

    # Freeze the selected model before the early-stopping diagnostic.
    winner = dict(
        min(
            rows,
            key=lambda row: row["cv_rmse_mean"],
        )
    )

    early_stopping = run_early_stopping(
        xgb_pipeline,
        best_xgb_params,
        train,
        fit_train,
        validation,
        rows,
        data_version,
    )

    pipeline, predictions, final_results = (
        evaluate_final_model(
            winner,
            candidates,
            train,
            test,
            rows,
            data_version,
        )
    )

    artifact = save_and_verify_model(
        pipeline,
        test,
        predictions,
    )

    experiments = pd.DataFrame(
        rows,
        columns=LOG_COLUMNS,
    )

    final_mask = experiments["run_id"].eq("FINAL")

    test_columns = [
        "test_rmse",
        "test_mae",
        "test_r2",
    ]

    assert len(experiments) == 63

    assert experiments["run_id"].is_unique

    assert experiments["data_version"].nunique() == 1

    assert final_mask.sum() == 1

    assert experiments.loc[
        ~final_mask,
        test_columns,
    ].isna().all().all()

    assert experiments.loc[
        final_mask,
        test_columns,
    ].notna().all().all()

    assert np.isfinite(
        experiments.loc[
            final_mask,
            test_columns,
        ].to_numpy(dtype=float)
    ).all()

    experiments.to_csv(
        EXPERIMENT_LOG_PATH,
        index=False,
        lineterminator="\n",
    )

    write_final_report(
        experiments,
        forest_results,
        early_stopping,
        final_results,
        artifact,
    )

    print("\nFinal Experiment Log Verification")
    print(f"Total experiment records: {len(experiments)}")
    print(f"FINAL records: {final_mask.sum()}")
    print("Test metrics exist only in the FINAL record.")
    print("All final experiment-log assertions passed.")
    print("\nETA regression pipeline completed.")