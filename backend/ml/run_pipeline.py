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
    print("[1/3] Veri yükleniyor ve ön işleme yapılıyor...")
    df, preprocess_summary = load_and_preprocess(build_sqlite=not args.skip_sqlite)
    print(
        f"      Temiz satır: {preprocess_summary['total_clean_rows']:,} "
        f"({preprocess_summary['year_min']}-{preprocess_summary['year_max']})"
    )

    print("[2/3] Keşifsel ve istatistiksel analizler (Ki-Kare, Cramér's V) hesaplanıyor...")
    analytics = generate_analytics(df, preprocess_summary)
    print(f"      {len(analytics['chi_square_tests'])} istatistiksel test tamamlandı.")

    print("[3/3] 3'lü zamansal ayrım, hiperparametre/eşik optimizasyonu ve ML eğitimi...")
    metrics = run_training_pipeline(
        df,
        train_start_year=args.train_start_year,
        train_end_year=args.train_end_year,
        val_year=args.val_year,
        test_year=args.test_year,
        max_train_rows=args.max_train_rows,
        search_train_rows=args.search_train_rows,
    )

    print("\n=== Eğitim, Doğrulama ve Nihai Test Özeti ===")
    si = metrics["split_info"]
    print(
        f"Eğitim ({si['train_years']}): {si['train_used_rows']:,} (havuz: {si['train_pool_rows']:,}) | "
        f"Doğrulama ({si['val_year']}): {si['val_rows']:,} | "
        f"Test ({si['test_year']}): {si['test_rows']:,}"
    )
    for _, m in metrics["models"].items():
        b_mt = m["baseline_metrics"]["metrics"]
        o_mt = m["metrics"]
        imp = m["improvement"]
        mult = m["class_multipliers"]
        print(
            f"- {m['display_name']}:\n"
            f"    Once  -> Acc={b_mt['accuracy']:.4f}, Macro-F1={b_mt['macro_f1']:.4f}, "
            f"Weighted-F1={b_mt['weighted_f1']:.4f}, "
            f"Fatal P/R={m['baseline_metrics']['per_class']['Fatal']['precision']:.4f}/"
            f"{m['baseline_metrics']['per_class']['Fatal']['recall']:.4f}\n"
            f"    Sonra -> Acc={o_mt['accuracy']:.4f}, Macro-F1={o_mt['macro_f1']:.4f} "
            f"(delta={imp['macro_f1_delta']:+.4f}), Weighted-F1={o_mt['weighted_f1']:.4f}, "
            f"Fatal P/R={m['per_class']['Fatal']['precision']:.4f}/{m['per_class']['Fatal']['recall']:.4f}\n"
            f"    Params: {m['best_params']} | Multipliers: {mult}"
        )
    print(f"En iyi model (Macro-F1): {metrics['best_model_by_macro_f1']}")
    print(f"Toplam süre: {time.perf_counter() - t_start:.1f}s")


if __name__ == "__main__":
    main()
