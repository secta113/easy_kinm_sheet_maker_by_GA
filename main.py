import multiprocessing
import pandas as pd
import numpy as np

# 他のモジュールから必要な関数や変数をインポート
from config import CONFIG, GA_PARAMS
from utils import init_worker, create_initial_shift, analyze_penalty, print_shift_table
from ga_engine import setup_ga, run_ga_loop, induce_variation_for_next_stage

def main():
    """勤務表自動作成プログラムのメイン処理。

    設定を読み込み、GAを複数回実行して最良のシフトを探索します。
    最終的なシフトとペナルティの詳細を出力します。
    """
    print("勤務表の自動作成を開始します...")

    # --- 1. 設定の読み込み ---
    staff_list = list(CONFIG["staff_data"].keys())
    year = CONFIG["target_year"]
    month = CONFIG["target_month"]
    requests_data = CONFIG["requests_data"]
    
    # --- 2. 10回実行してベストを探すループ ---
    best_overall_individual = None
    best_overall_score = float('inf')

    num_trials = 10
    for i in range(num_trials):
        print(f"\n{'='*20} 試行 {i+1}/{num_trials} {'='*20}")

        # --- 3. GAのセットアップ ---
        initial_shift = create_initial_shift(staff_list, year, month, requests_data)
        toolbox = setup_ga(initial_shift, CONFIG["staff_data"], staff_list, CONFIG["min_veterans_on_duty"], year, month, requests_data)

        pool = multiprocessing.Pool(initializer=init_worker)
        toolbox.register("map", pool.map)
        print(f"{multiprocessing.cpu_count()}個のCPUコアを使用して並列計算を実行します。")

        # --- ステージ1の実行 ---
        print("\n--- 最適化ステージ1開始 ---")
        pop_s1 = toolbox.population(n=GA_PARAMS["POP_SIZE"])
        pop_s1, hof_s1 = run_ga_loop(pop_s1, toolbox, GA_PARAMS["CXPB"], GA_PARAMS["MUTPB"], 
                                     GA_PARAMS["STAGE1_MAX_GEN"], GA_PARAMS["STAGE1_TARGET_SCORE"], 
                                     GA_PARAMS["STAGE1_STAGNATION"], f"試行{i+1} ステージ1")
        
        current_best_individual = hof_s1[0]
        current_best_penalty = current_best_individual.fitness.values[0]
        print(f"\n--- 試行{i+1} ステージ1完了 --- 最終スコア: {current_best_penalty:.2f}")

        # --- ステージ2の実行条件チェック ---
        if current_best_penalty >= GA_PARAMS["STAGE2_THRESHOLD"]:
            print(f"\n--- スコアが{GA_PARAMS['STAGE2_THRESHOLD']}以上のため、最適化ステージ2を開始します ---")
            
            pop_s2 = induce_variation_for_next_stage(toolbox, current_best_individual, GA_PARAMS["POP_SIZE"], GA_PARAMS["STAGE2_MUTATION_PROB"])
            
            pop_s2, hof_s2 = run_ga_loop(pop_s2, toolbox, GA_PARAMS["CXPB"], GA_PARAMS["MUTPB"], 
                                         GA_PARAMS["STAGE2_MAX_GEN"], GA_PARAMS["STAGE2_TARGET_SCORE"], 
                                         None, f"試行{i+1} ステージ2")
            
            current_best_individual = hof_s2[0]
            current_best_penalty = current_best_individual.fitness.values[0]
            print(f"\n--- 試行{i+1} ステージ2完了 --- 最終スコア: {current_best_penalty:.2f}")
        else:
            print(f"\n--- スコアが{GA_PARAMS['STAGE2_THRESHOLD']}未満のため、ステージ1の結果を使用します ---")

        pool.close()

        # --- 全試行の中でのベストを更新 ---
        if current_best_penalty < best_overall_score:
            print(f"\n>>> 全体ベストスコア更新！ {best_overall_score:.2f} -> {current_best_penalty:.2f} <<<")
            best_overall_score = current_best_penalty
            best_overall_individual = current_best_individual

        # スコアが10以下になったら、全試行を終了
        if best_overall_score <= 10:
            print(f"\n十分良いスコア({best_overall_score:.2f})に到達したため、全ての試行を終了します。")
            break

    # --- 5. 最終結果の表示 ---
    print(f"\n\n{'='*20} 全ての試行が完了しました {'='*20}")
    print(f"最終的なベストスコア: {best_overall_score}")

    initial_shift = create_initial_shift(staff_list, year, month, requests_data)
    final_shift_np = initial_shift.copy()
    if best_overall_individual is not None:
        final_shift_np[final_shift_np == -1] = best_overall_individual
    
    df = pd.DataFrame(final_shift_np, index=staff_list, columns=[f"{d+1}日" for d in range(final_shift_np.shape[1])])
    df = df.replace({1: "出", 0: "休"})

    # 【NEW】デバッグ用にCSVファイルへ出力
    try:
        # 日本語(Shift-JIS)環境のExcelで文字化けしないように 'utf-8-sig' を指定
        df.to_csv('debug_output.csv', encoding='utf-8-sig')
        print("\nデバッグ用に 'debug_output.csv' を出力しました。")
    except Exception as e:
        print(f"\nCSVファイルの出力に失敗しました: {e}")

    print_shift_table(df, final_shift_np, year, month)
    
    analyze_penalty(final_shift_np, list(CONFIG["staff_data"].values()), staff_list, CONFIG["min_veterans_on_duty"], year, month, requests_data)


if __name__ == "__main__":
    main()
