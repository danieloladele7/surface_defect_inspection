import argparse
from surface_defect_rcad.pipeline import ensure_dataset_layout, run_single_category_experiment

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', required=True, choices=['mvtec_ad2','mvtec_loco','visa'])
    parser.add_argument('--category', required=True)
    parser.add_argument('--shots', type=int, default=0)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    root = str(ensure_dataset_layout(args.dataset))
    run_single_category_experiment(
        dataset_name=args.dataset,
        root=root,
        category=args.category,
        shots=args.shots,
        seed=args.seed,
    )

if __name__ == "__main__":
    main()
