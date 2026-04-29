import argparse
from surface_defect_rcad.pipeline import run_experiment_suite, cfg, discover_dataset_categories

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--categories', nargs='*', default=None)
    parser.add_argument('--shots', nargs='*', type=int, default=None)
    parser.add_argument('--seed', type=int, default=cfg.seed)
    args = parser.parse_args()

    categories = args.categories or (discover_dataset_categories("mvtec_ad2") or list(cfg.mvtec_ad2_categories))
    shots = args.shots or list(cfg.label_efficiency_shots)
    run_experiment_suite("mvtec_ad2", categories=categories, shots_list=shots, seed=args.seed)

if __name__ == "__main__":
    main()
