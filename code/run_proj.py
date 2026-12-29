
## run_proj.py
## Run the whole project step by step

from pathlib import Path
import time

import load_data
import plot_data
import preprocess
import decision_tree
import fine_tune
import dt_test

BASE_DIR = Path(__file__).resolve().parent


def run_step(name, func):
    print("\n" + "=" * 60)
    print(name)
    print("=" * 60)
    start = time.time()
    func()
    print(">> done in %.1f sec" % (time.time() - start))


def main():
    total = time.time()
    steps = [
        ("STEP 1 : Load data", load_data.main),
        ("STEP 2 : Plot data (EDA)", plot_data.main),
        ("STEP 3 : Preprocess", preprocess.main),
        ("STEP 4 : Train baseline Decision Tree", decision_tree.main),
        ("STEP 5 : Fine tune parameters", fine_tune.main),
        ("STEP 6 : Test models", dt_test.main),
    ]

    for name, func in steps:
        try:
            run_step(name, func)
        except Exception as exc:
            print(f"\n[ERROR] Failed at {name}: {exc}")
            raise

    print("\nAll steps finished in %.1f sec" % (time.time() - total))
    print(f"See results in {BASE_DIR / 'result_csv'} and {BASE_DIR / 'result_plot'}")


if __name__ == "__main__":
    main()
