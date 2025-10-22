import streamlit as st
import pandas as pd
import numpy as np
import multiprocessing
import calendar
from io import StringIO
import sys
import threading
from datetime import datetime
import os
from streamlit.runtime.scriptrunner import add_script_run_ctx, get_script_run_ctx

# 他のモジュールから必要な関数や変数をインポート
from config import CONFIG, GA_PARAMS
from utils import init_worker, create_initial_shift, analyze_penalty, print_shift_table
from ga_engine import setup_ga, run_ga_loop, induce_variation_for_next_stage
from data_manager import (
    initialize_data_storage,
    load_staff_data_for_month, save_staff_data_for_month,
    load_requests_data, save_requests_data,
    save_generated_schedule, get_generated_schedules,
    set_official_schedule, get_official_schedule,
    delete_generated_schedule
)

# --- アプリケーションの初期化 ---
initialize_data_storage()

# セッションステートの初期化
if 'running' not in st.session_state:
    st.session_state.running = False

def run_optimization_process(results_container, staff_data, year, month, requests_data):
    """
    GAの最適化プロセス全体を実行する関数。
    この関数はバックグラウンドスレッドで実行されます。
    """
    staff_list = list(staff_data.keys())
    best_overall_individual = None
    best_overall_score = float('inf')
    full_log_records = []

    num_trials = 10
    for i in range(num_trials):
        trial_log = [f"\n{'='*20} 試行 {i+1}/{num_trials} {'='*20}"]

        initial_shift = create_initial_shift(staff_list, year, month, requests_data)
        toolbox = setup_ga(initial_shift, staff_data, staff_list, CONFIG["min_veterans_on_duty"], year, month, requests_data)

        if sys.platform.startswith('win') or sys.platform.startswith('darwin'):
            pool = multiprocessing.get_context("spawn").Pool(initializer=init_worker)
        else:
            pool = multiprocessing.Pool(initializer=init_worker)
            
        toolbox.register("map", pool.map)
        trial_log.append(f"{multiprocessing.cpu_count()}個のCPUコアを使用して並列計算を実行します。")

        trial_log.append("\n--- 最適化ステージ1開始 ---")
        pop_s1 = toolbox.population(n=GA_PARAMS["POP_SIZE"])
        pop_s1, hof_s1, logs_s1 = run_ga_loop(pop_s1, toolbox, GA_PARAMS["CXPB"], GA_PARAMS["MUTPB"], 
                                             GA_PARAMS["STAGE1_MAX_GEN"], GA_PARAMS["STAGE1_TARGET_SCORE"], 
                                             GA_PARAMS["STAGE1_STAGNATION"], f"試行{i+1} ステージ1")
        trial_log.extend(logs_s1)
        
        current_best_individual = hof_s1[0]
        current_best_penalty = current_best_individual.fitness.values[0]
        trial_log.append(f"\n--- 試行{i+1} ステージ1完了 --- 最終スコア: {current_best_penalty:.2f}")

        if current_best_penalty >= GA_PARAMS["STAGE2_THRESHOLD"]:
            trial_log.append(f"\n--- スコアが{GA_PARAMS['STAGE2_THRESHOLD']}以上のため、最適化ステージ2を開始します ---")
            pop_s2, log_msg_s2 = induce_variation_for_next_stage(toolbox, current_best_individual, GA_PARAMS["POP_SIZE"], GA_PARAMS["STAGE2_MUTATION_PROB"])
            trial_log.append(log_msg_s2)
            pop_s2, hof_s2, logs_s2 = run_ga_loop(pop_s2, toolbox, GA_PARAMS["CXPB"], GA_PARAMS["MUTPB"], 
                                                 GA_PARAMS["STAGE2_MAX_GEN"], GA_PARAMS["STAGE2_TARGET_SCORE"], 
                                                 None, f"試行{i+1} ステージ2")
            trial_log.extend(logs_s2)
            current_best_individual = hof_s2[0]
            current_best_penalty = current_best_individual.fitness.values[0]
            trial_log.append(f"\n--- 試行{i+1} ステージ2完了 --- 最終スコア: {current_best_penalty:.2f}")
        else:
            trial_log.append(f"\n--- スコアが{GA_PARAMS['STAGE2_THRESHOLD']}未満のため、ステージ1の結果を使用します ---")

        pool.close()
        pool.join()

        if current_best_penalty < best_overall_score:
            trial_log.append(f"\n>>> 全体ベストスコア更新！ {best_overall_score:.2f} -> {current_best_penalty:.2f} <<<")
            best_overall_score = current_best_penalty
            best_overall_individual = current_best_individual
        
        full_log_records.extend(trial_log)
        
        if best_overall_score <= 10:
            full_log_records.append(f"\n十分良いスコア({best_overall_score:.2f})に到達したため、全ての試行を終了します。")
            break
    
    results_container['best_individual'] = best_overall_individual
    results_container['best_score'] = best_overall_score
    results_container['logs'] = full_log_records

def validate_inputs(staff_df, requests_df, year, month):
    """スタッフ情報と休暇希望の入力値をバリデーションします。"""
    error_messages = []
    
    # スタッフ情報のバリデーション
    valid_staff_df = staff_df.dropna(subset=['氏名']).copy()
    valid_staff_df['氏名'] = valid_staff_df['氏名'].astype(str).str.strip()
    valid_staff_df = valid_staff_df[valid_staff_df['氏名'] != '']
    
    if valid_staff_df['氏名'].duplicated().any():
        duplicates = valid_staff_df[valid_staff_df['氏名'].duplicated()]['氏名'].tolist()
        error_messages.append(f"スタッフ情報の「氏名」が重複しています: {', '.join(duplicates)}")
    
    if 'status' in valid_staff_df.columns and valid_staff_df['status'].isnull().any():
        error_messages.append("スタッフ情報の「ステータス」が選択されていない行があります。")
        
    staff_names = list(valid_staff_df['氏名'].unique())

    # 休暇希望のバリデーション
    for index, row in requests_df.iterrows():
        req_name = row['氏名']
        date_input = str(row['日付']).strip()

        if pd.isna(req_name) or not str(req_name).strip():
            continue
        
        if not date_input:
            error_messages.append(f"休暇希望の {index + 1} 行目（{req_name}さん）に日付が入力されていません。")
            continue
            
        try:
            if "/" in date_input:
                parts = date_input.split('/')
                m, d = int(parts[0]), int(parts[1])
                if m != month:
                    error_messages.append(f"日付「{date_input}」の月が、選択中の月（{month}月）と一致しません。")
                    continue
                day = d
            else:
                day = int(date_input)
            
            _, num_days_in_month = calendar.monthrange(year, month)
            if not 1 <= day <= num_days_in_month:
                 error_messages.append(f"日付「{day}」は{month}月の日付として正しくありません。")
                 continue
        except (ValueError, IndexError):
            error_messages.append(f"日付「{date_input}」の形式が正しくありません。「dd」または「MM/dd」形式で入力してください。")
            continue

        if req_name not in staff_names:
            error_messages.append(f"休暇希望の {index + 1} 行目の「{req_name}」さんはスタッフ情報に存在しません。")

    return error_messages

# --- Streamlit UIの定義 ---

st.set_page_config(page_title="勤務表自動作成ツール", layout="wide")
st.title('勤務表自動作成ツール 勤務くん')

# --- サイドバー (設定入力) ---
with st.sidebar:
    st.title('⚙️ 基本設定')

    year = st.number_input('対象年', min_value=2024, max_value=2030, value=datetime.now().year)
    month = st.number_input('対象月', min_value=1, max_value=12, value=datetime.now().month)
    
    current_ym_key = f"{year}-{month:02d}"

    # --- スタッフ情報 ---
    st.subheader('スタッフ情報')
    if 'staff_df' not in st.session_state or st.session_state.get('current_ym_staff') != current_ym_key:
        st.session_state.current_ym_staff = current_ym_key
        staff_data = load_staff_data_for_month(year, month, CONFIG["staff_data"])
        st.session_state.staff_df = pd.DataFrame([{'氏名': name, 'status': data.get('status', 'ベテラン')} for name, data in staff_data.items()])

    edited_staff_df = st.data_editor(
        st.session_state.staff_df,
        num_rows="dynamic", 
        key="staff_editor",
        column_config={"status": st.column_config.SelectboxColumn("ステータス", options=["ベテラン", "初心者"], required=True)}
    )
    
    if not edited_staff_df.equals(st.session_state.staff_df):
        st.warning('スタッフ情報が変更されています。「スタッフ情報を保存」ボタンを押してください。')

    if st.button('スタッフ情報を保存'):
        errors = validate_inputs(edited_staff_df, pd.DataFrame()) # スタッフ情報のみバリデーション
        if errors:
            for msg in errors:
                st.error(msg)
        else:
            st.session_state.staff_df = edited_staff_df.copy().dropna(subset=['氏名'])
            save_staff_data_for_month(st.session_state.staff_df, year, month)
            st.success('スタッフ情報を保存しました！')
            st.rerun()

    # --- 休暇希望 ---
    st.subheader('休暇希望')
    if 'requests_df' not in st.session_state or st.session_state.get('current_ym_req') != current_ym_key:
        st.session_state.current_ym_req = current_ym_key
        requests_data = load_requests_data(year, month, CONFIG["requests_data"])
        requests_df_from_file = pd.DataFrame([{'日付': day, '氏名': name, '種類': req_type} for day, reqs in requests_data.items() for name, req_type in reqs.items()])
        
        # 【修正】'日付'列を文字列型に変換してエラーを回避
        if not requests_df_from_file.empty:
            requests_df_from_file['日付'] = requests_df_from_file['日付'].astype(str)
        
        st.session_state.requests_df = requests_df_from_file.copy()
        if '削除' not in st.session_state.requests_df.columns:
            st.session_state.requests_df['削除'] = False
    
    staff_names_for_dropdown = list(st.session_state.staff_df['氏名'].dropna().unique())
    if not staff_names_for_dropdown:
        staff_names_for_dropdown = [""]

    edited_requests_df = st.data_editor(
        st.session_state.requests_df,
        num_rows="dynamic",
        column_config={
            "日付": st.column_config.TextColumn("日付(dd or MM/dd)", required=True),
            "氏名": st.column_config.SelectboxColumn("氏名", options=staff_names_for_dropdown, required=True),
            "種類": st.column_config.SelectboxColumn("種類", options=["有", "希1", "希2", "希3", "希4"], required=True),
            "削除": st.column_config.CheckboxColumn("削除", default=False)
        },
        key=f'requests_editor_{current_ym_key}'
    )
    st.session_state.requests_df = edited_requests_df
    
    col1, col2 = st.columns(2)
    with col1:
        if st.button("全選択/解除", use_container_width=True):
            current_selection_state = st.session_state.requests_df['削除'].all()
            st.session_state.requests_df['削除'] = not current_selection_state
            st.rerun()
    with col2:
        if st.button('選択した希望を削除', type="secondary", use_container_width=True):
            st.session_state.requests_df = st.session_state.requests_df[st.session_state.requests_df['削除'] == False]
            st.rerun()

    if st.button('休暇情報を保存', use_container_width=True):
        requests_to_save = st.session_state.requests_df.drop(columns=['削除'], errors='ignore')
        save_requests_data(requests_to_save, year, month)
        st.success(f'{year}年{month}月の休暇情報を保存しました。')
        st.rerun()


# --- メイン画面 ---

# 1. 公式シフトの表示
st.header(f"⭐ {year}年{month}月の公式勤務表")
official_schedule_df = get_official_schedule(year, month)
if official_schedule_df is not None:
    st.dataframe(official_schedule_df)
else:
    st.info("この月の公式勤務表はまだありません。")

# 2. 勤務表作成ボタン
if st.button('新しい勤務表を作成する', type="primary", use_container_width=True, disabled=st.session_state.running):
    active_requests_df = st.session_state.requests_df[st.session_state.requests_df['削除'] == False]
    errors = validate_inputs(st.session_state.staff_df, active_requests_df, year, month)
    if errors:
        for msg in errors:
            st.error(msg)
    else:
        st.session_state.running = True
        st.rerun()

# --- 実行中の処理 ---
if st.session_state.running:
    try:
        with st.spinner('勤務表を計算中... しばらくお待ちください'):
            staff_data_from_ui = {row['氏名']: {'status': row['status']} for index, row in st.session_state.staff_df.iterrows() if row['氏名']}
            
            final_requests_df = st.session_state.requests_df[st.session_state.requests_df['削除'] == False].drop(columns=['削除'])
            requests_data_from_ui = {}
            for index, row in final_requests_df.iterrows():
                if pd.notna(row['氏名']) and str(row['氏名']).strip():
                    date_input = str(row['日付']).strip()
                    if "/" in date_input:
                        day = int(date_input.split('/')[1])
                    else:
                        day = int(date_input)
                    
                    if day not in requests_data_from_ui: requests_data_from_ui[day] = {}
                    requests_data_from_ui[day][row['氏名']] = row['種類']
            
            save_requests_data(final_requests_df, year, month)

            results = {}
            ctx = get_script_run_ctx()
            thread = threading.Thread(target=run_optimization_process, args=(results, staff_data_from_ui, year, month, requests_data_from_ui))
            if ctx: add_script_run_ctx(thread, ctx)
            thread.start()
            thread.join()

        best_overall_score = results.get('best_score', float('inf'))
        best_overall_individual = results.get('best_individual')
        full_log_records = results.get('logs', [])
        staff_list = list(staff_data_from_ui.keys())

        st.subheader("最適化完了")
        st.success(f"最終的なベストスコア: {best_overall_score}")

        initial_shift = create_initial_shift(staff_list, year, month, requests_data_from_ui)
        final_shift_np = initial_shift.copy()
        if best_overall_individual is not None:
            final_shift_np[final_shift_np == -1] = best_overall_individual
        
        columns = [f"{d+1}日" for d in range(final_shift_np.shape[1])]
        df = pd.DataFrame(final_shift_np, index=staff_list, columns=columns)
        df_display = df.replace({1: "出", 0: "休"})

        st.subheader("最適な勤務表")
        st.dataframe(df_display)
        save_generated_schedule(df_display, year, month)
        st.info("この勤務表はログとして保存されました。下の一覧から公式の勤務表として採用できます。")
        
        st.subheader("サマリーとペナルティ詳細")
        summary_stream = StringIO()
        original_stdout = sys.stdout
        sys.stdout = summary_stream
        
        print_shift_table(df_display, final_shift_np, year, month)
        analyze_penalty(final_shift_np, list(staff_data_from_ui.values()), staff_list, CONFIG["min_veterans_on_duty"], year, month, requests_data_from_ui)
        sys.stdout = original_stdout
        st.code(summary_stream.getvalue())

        with st.expander("実行ログを表示"):
            st.code("\n".join(full_log_records))

    finally:
        st.session_state.running = False
        st.rerun()


# 3. 生成済みシフトの一覧
st.header("📄 生成済みシフトのログ")
generated_files = get_generated_schedules(year, month)
if generated_files:
    for file in sorted(generated_files, reverse=True):
        with st.expander(f"ログ: {os.path.basename(file)}"):
            df = pd.read_csv(file, index_col=0)
            st.dataframe(df)
            
            try:
                temp_staff_list = df.index.tolist()
                temp_staff_data = load_staff_data_for_month(year, month, CONFIG["staff_data"])
                temp_staff_info = {name: data for name, data in temp_staff_data.items() if name in temp_staff_list}
                
                temp_requests_data = load_requests_data(year, month, {})
                temp_shift_np = df.apply(lambda x: x.map({"出": 1, "休": 0})).to_numpy(dtype=int)

                summary_stream = StringIO()
                original_stdout = sys.stdout
                sys.stdout = summary_stream
                
                print_shift_table(df, temp_shift_np, year, month)
                analyze_penalty(temp_shift_np, list(temp_staff_info.values()), temp_staff_list, CONFIG["min_veterans_on_duty"], year, month, temp_requests_data)
                
                sys.stdout = original_stdout
                st.code(summary_stream.getvalue())
            except Exception as e:
                st.warning(f"サマリーの表示中にエラーが発生しました: {e}")

            col1, col2 = st.columns(2)
            with col1:
                if st.button("このシフトを公式にする", key=f"official_{file}", use_container_width=True):
                    set_official_schedule(file, year, month)
                    st.success(f"{os.path.basename(file)} を公式の勤務表として採用しました！")
                    st.rerun()
            
            with col2:
                if st.button("このログを削除", key=f"delete_{file}", type="secondary", use_container_width=True):
                    if delete_generated_schedule(file):
                        st.success(f"ログファイル {os.path.basename(file)} を削除しました。")
                        st.rerun()
                    else:
                        st.error("ログファイルの削除に失敗しました。")
else:
    st.info("この月に生成された勤務表ログはまだありません。")
