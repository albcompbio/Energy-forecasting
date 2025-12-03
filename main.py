import argparse
from src.main_data_setup import main as data_setup
# from src.models.baselines import train_baselines # Placeholder
# from src.models.foundation import run_foundation_model # Placeholder

def main():
    parser = argparse.ArgumentParser(description="Weather-Adaptive Energy Forecasting")
    parser.add_argument("--mode", type=str, default="data", choices=["data", "train", "eval", "all", "dashboard"], help="Mode to run")
    args = parser.parse_args()

    if args.mode in ["data", "all"]:
        print("Running data setup...")
        data_setup()

    if args.mode in ["train", "all"]:
        print("Running training and evaluation...")
        from src.train import run_training_and_evaluation
        run_training_and_evaluation()

    if args.mode in ["eval", "all"]:
        print("Running extreme weather analysis...")
        from src.evaluation.analysis import analyze_extreme_weather
        analyze_extreme_weather()

    if args.mode == "dashboard":
        print("Starting dashboard...")
        import os
        os.system("streamlit run app/dashboard.py")

if __name__ == "__main__":
    main()
