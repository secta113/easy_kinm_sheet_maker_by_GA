import os
import time
import random
import calendar
import numpy as np
import pandas as pd

def init_worker():
    """並列処理の各ワーカープロセスを初期化します。

    OSが提供する高品質な乱数 (os.urandom) を使用して、
    各ワーカーにユニークな乱数シードを設定します。
    これにより、プロセスの多様性を最大限に確保します。
    """
    seed = int.from_bytes(os.urandom(4), 'little')
    random.seed(seed)
    np.random.seed(seed)

def create_initial_shift(staff_list, year, month, requests_data):
    """固定の休みを反映した初期シフト配列を生成します。

    Args:
        staff_list (list[str]): スタッフ名のリスト。
        year (int): 対象の年。
        month (int): 対象の月。
        requests_data (dict): 休暇申請のデータ。

    Returns:
        numpy.ndarray: 初期シフト配列。
    """
    num_days = calendar.monthrange(year, month)[1]
    num_staff = len(staff_list)
    shift = np.full((num_staff, num_days), -1, dtype=int)

    for day in range(num_days):
        date = day + 1
        if calendar.weekday(year, month, date) == 3: # Thursday
            shift[:, day] = 0
        
        if date in requests_data:
            for i, staff_name in enumerate(staff_list):
                if staff_name in requests_data[date] and requests_data[date][staff_name] == "有":
                    shift[i, day] = 0
    return shift

def analyze_penalty(final_shift, staff_info, staff_list, min_veterans, year, month, requests_data):
    """最終的なシフトのペナルティ内訳を分析して表示します。

    各ルールの違反回数を計算し、詳細なレポートを出力します。

    Args:
        final_shift (numpy.ndarray): 最終的なシフト配列（0と1で構成）。
        staff_info (list[dict]): スタッフ情報のリスト。
        staff_list (list[str]): スタッフ名のリスト。
        min_veterans (int): 最低出勤ベテラン人数。
        year (int): 対象の年。
        month (int): 対象の月。
        requests_data (dict): 休暇申請データ。
    """
    details = {
        "最低出勤人数違反 (日)": 0,
        "4連勤以上違反 (回)": 0,
        "希望休違反 (第1)": 0,
        "希望休違反 (第2)": 0,
        "希望休違反 (第3)": 0,
        "月間出勤日数の公平性違反 (人)": 0,
        "3日以上連続休日違反 (回)": 0,
        "週末出勤の公平性違反 (人)": 0,
        "3連勤の発生 (回)": 0,
    }
    
    num_staff, num_days = final_shift.shape
    
    # 1. 最低出勤人数
    for day in range(num_days):
        date = day + 1
        if calendar.weekday(year, month, date) == 3: continue
        # 【修正】キーを "ステータス" から "status" に統一
        veterans_on_duty = sum(1 for i, s in enumerate(staff_info) if s["status"] == "ベテラン" and final_shift[i, day] == 1)
        if veterans_on_duty < min_veterans:
            details["最低出勤人数違反 (日)"] += 1

    # 2. 4連勤以上
    for i in range(num_staff):
        consecutive_work = 0
        for day in range(num_days):
            if final_shift[i, day] == 1:
                consecutive_work += 1
            else:
                consecutive_work = 0
            if consecutive_work >= 4:
                details["4連勤以上違反 (回)"] += 1

    # 3. 希望休
    for day_num, req_info in requests_data.items():
        day_idx = day_num - 1
        for staff_name, req_type in req_info.items():
            staff_idx = staff_list.index(staff_name)
            if final_shift[staff_idx, day_idx] == 1:
                if req_type == "希1": details["希望休違反 (第1)"] += 1
                elif req_type == "希2": details["希望休違反 (第2)"] += 1
                elif req_type == "希3": details["希望休違反 (第3)"] += 1
    
    # 4. 月間出勤日数
    total_work_days = np.sum(final_shift)
    if total_work_days > 0:
        avg_work_days = total_work_days / num_staff
        allowed_diff = avg_work_days * 0.05
        for i in range(num_staff):
            if abs(np.sum(final_shift[i, :]) - avg_work_days) > allowed_diff:
                details["月間出勤日数の公平性違反 (人)"] += 1

    # 5. 3日以上連続休日
    for i in range(num_staff):
        consecutive_off = 0
        for day in range(num_days):
            if final_shift[i, day] == 0:
                consecutive_off += 1
            else:
                consecutive_off = 0
            if consecutive_off >= 3:
                details["3日以上連続休日違反 (回)"] += 1
    
    # 6. 週末出勤
    weekend_work_counts = [0] * num_staff
    for day in range(num_days):
        weekday = calendar.weekday(year, month, day + 1)
        if weekday == 5 or weekday == 6:
            for i in range(num_staff):
                if final_shift[i, day] == 1:
                    weekend_work_counts[i] += 1
    if sum(weekend_work_counts) > 0:
        avg_weekend_work = np.mean(weekend_work_counts)
        for count in weekend_work_counts:
            if abs(count - avg_weekend_work) > 1:
                details["週末出勤の公平性違反 (人)"] += 1

    # 7. 3連勤
    for i in range(num_staff):
        padded_shift = np.pad(final_shift[i, :], 1, 'constant', constant_values=0)
        for day in range(len(padded_shift) - 3):
            if np.array_equal(padded_shift[day:day+5], [0, 1, 1, 1, 0]):
                details["3連勤の発生 (回)"] += 1
    
    print("\n--- ペナルティ詳細 ---")
    has_penalty = False
    for key, value in details.items():
        if value > 0:
            print(f"{key}: {value}")
            has_penalty = True
    if not has_penalty:
        print("ペナルティはありません。完璧なシフトです！")

def print_shift_table(df, final_shift_np, year, month):
    """最終的なシフト表とサマリーを見やすく整形してコンソールに出力します。

    Args:
        df (pd.DataFrame): 表示用のpandas DataFrame（"出", "休"を含む）。
        final_shift_np (numpy.ndarray): 計算用のNumPy配列（1, 0を含む）。
        year (int): 対象の年。
        month (int): 対象の月。
    """
    print("\n--- サマリー ---")
    print(f"月間総出勤日数: {np.sum(final_shift_np)}")
    for i, staff_name in enumerate(df.index):
        work_days = np.sum(final_shift_np[i, :])
        weekend_days = 0
        for day_idx, work_status in enumerate(final_shift_np[i]):
            if work_status == 1:
                weekday = calendar.weekday(year, month, day_idx + 1)
                if weekday == 5 or weekday == 6:
                    weekend_days += 1
        print(f"{staff_name}: {work_days}日 (うち週末: {weekend_days}日)")
