import argparse
import time

from backend.ml.analysis import generate_analytics
from backend.ml.config import (
    DEFAULT_MAX_TRAIN_ROWS,
    DEFAULT_SEARCH_TRAIN_ROWS,
    TEST_YEAR,
    TRAIN_END_YEAR,
    TRAIN_START_YEAR,
    VAL_YEAR,
)
from backend.ml.preprocess import load_and_preprocess
from backend.ml.train import run_training_pipeline


def main() -> None:
    parser = argparse.ArgumentParser(
        description="UK STATS19 Trafik Kazası Şiddeti Veri İşleme, Analiz ve ML Pipeline"
    )
    parser.add_argument("--train-start-year", type=int, default=TRAIN_START_YEAR)
    parser.add_argument("--train-end-year", type=int, default=TRAIN_END_YEAR)
    parser.add_argument("--val-year", type=int, default=VAL_YEAR)
    parser.add_argument("--test-year", type=int, default=TEST_YEAR)
    parser.add_argument(
        "--max-train-rows",
        type=int,
        default=DEFAULT_MAX_TRAIN_ROWS,
        help="0 verilirse tüm eğitim havuzu kullanılır; aksi halde stratified alt örneklem alınır.",
    )
    parser.add_argument(
        "--search-train-rows",
        type=int,
        default=DEFAULT_SEARCH_TRAIN_ROWS,
        help="Hiperparametre aramasında kullanılacak stratified eğitim alt örneklem boyutu.",
    )
    parser.add_argument(
        "--skip-sqlite",
        action="store_true",
        help="Mevcut SQLite veritabanını yeniden oluşturmayı atla.",
    )
    args = parser.parse_args()

    t_start = time.perf_counter()
    print("[1/3] Veri yukleniyor, Vehicle_Information.csv gruplaniyor ve on isleme yapiliyor...")
    df, preprocess_summary = load_and_preprocess(
        build_sqlite=not args.skip_sqlite,
        include_vehicles=True,
    )
    print(
        f"      Temiz kaza satiri: {preprocess_summary['total_clean_rows']:,} "
        f"({preprocess_summary['year_min']}-{preprocess_summary['year_max']})"
    )
    veh_info = preprocess_summary.get("vehicle_integration")
    if veh_info:
        print(
            f"      Arac eslesmesi: {veh_info['matched_accidents']:,} / "
            f"{veh_info['total_accidents']:,} (%{veh_info['overall_match_rate_pct']:.2f})"
        )

    print("[2/3] Kesifsel ve istatistiksel analizler (Ki-Kare, Cramer's V) hesaplaniyor...")
    analytics = generate_analytics(df, preprocess_summary)
    print(f"      {len(analytics['chi_square_tests'])} istatistiksel test tamamlandi.")

    print("[3/3] 3 asamali egitim (Yol/Cevre -> Optimize -> +Arac Optimize) baslatiliyor...")
    metrics = run_training_pipeline(
        df,
        train_start_year=args.train_start_year,
        train_end_year=args.train_end_year,
        val_year=args.val_year,
        test_year=args.test_year,
        max_train_rows=args.max_train_rows,
        search_train_rows=args.search_train_rows,
        preprocess_summary=preprocess_summary,
    )

    print("\n=== 3 Asamali Karsilastirma Ozeti (Test Yili) ===")
    si = metrics["split_info"]
    print(
        f"Egitim ({si['train_years']}): {si['train_used_rows']:,} (havuz: {si['train_pool_rows']:,}) | "
        f"Dogrulama ({si['val_year']}): {si['val_rows']:,} | "
        f"Test ({si['test_year']}): {si['test_rows']:,}"
    )
    print(f"Secilen ozellik sayisi: {si['selected_features_count']} (arac: {len(si['vehicle_selected_features'])})")
    prog = metrics["progression_comparison"]["models"]
    for mk in ["logistic_regression", "random_forest", "xgboost"]:
        pm = prog[mk]
        print(f"\n- {pm['display_name']}:")
        for st_key, st_name in [
            ("accident_only_baseline", "Asama 1 (Yol Base)"),
            ("accident_only_optimized", "Asama 2 (Yol Opt) "),
            ("with_vehicle_optimized", "Asama 3 (+Arac)   "),
        ]:
            st = pm[st_key]
            mt = st["metrics"]
            pc = st["per_class"]
            print(
                f"    {st_name} | Acc={mt['accuracy']:.4f} MF1={mt['macro_f1']:.4f} | "
                f"Slight F1={pc['Slight']['f1']:.4f} (P={pc['Slight']['precision']:.4f}/R={pc['Slight']['recall']:.4f}) | "
                f"Serious F1={pc['Serious']['f1']:.4f} (P={pc['Serious']['precision']:.4f}/R={pc['Serious']['recall']:.4f}) | "
                f"Fatal F1={pc['Fatal']['f1']:.4f} (P={pc['Fatal']['precision']:.4f}/R={pc['Fatal']['recall']:.4f})"
            )
    print(f"\nEn iyi model (Macro-F1): {metrics['best_model_by_macro_f1']}")
    print(f"Toplam sure: {time.perf_counter() - t_start:.1f}s")


if __name__ == "__main__":
    main()
