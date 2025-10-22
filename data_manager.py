import os
import json
import pandas as pd
import glob
from datetime import datetime
from dateutil.relativedelta import relativedelta

# --- データ保存用ディレクトリの定義 ---
DATA_DIR = "data"
STAFF_FILE = os.path.join(DATA_DIR, "staff_data.json")
REQUESTS_DIR = os.path.join(DATA_DIR, "requests")
SCHEDULES_DIR = os.path.join(DATA_DIR, "schedules")
OFFICIAL_DIR = os.path.join(DATA_DIR, "official_schedules")

def initialize_data_storage():
    """アプリケーションに必要なデータ保存ディレクトリを作成します。"""
    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(REQUESTS_DIR, exist_ok=True)
    os.makedirs(SCHEDULES_DIR, exist_ok=True)
    os.makedirs(OFFICIAL_DIR, exist_ok=True)

def _load_all_staff_data():
    """すべてのスタッフ情報をJSONファイルから読み込みます。

    Returns:
        dict: 全ての月のスタッフ情報を含む辞書。
    """
    if os.path.exists(STAFF_FILE):
        with open(STAFF_FILE, 'r', encoding='utf-8') as f:
            try:
                return json.load(f)
            except json.JSONDecodeError:
                return {}
    return {}

def save_staff_data_for_month(staff_df, year, month):
    """指定された年月のスタッフ情報をJSONファイルに保存します。

    Args:
        staff_df (pd.DataFrame): 保存するスタッフ情報のDataFrame。
        year (int): 対象の年。
        month (int): 対象の月。
    """
    all_data = _load_all_staff_data()
    ym_key = f"{year}-{month:02d}"
    
    staff_data_dict = staff_df.set_index('氏名').to_dict('index')
    all_data[ym_key] = staff_data_dict
    
    with open(STAFF_FILE, 'w', encoding='utf-8') as f:
        json.dump(all_data, f, ensure_ascii=False, indent=4)

def load_staff_data_for_month(year, month, default_staff_data):
    """指定された年月のスタッフ情報を読み込みます。

    データが存在しない場合は、前月のデータを引き継ぎます。
    前月のデータもなければ、デフォルト設定を使用します。

    Args:
        year (int): 対象の年。
        month (int): 対象の月。
        default_staff_data (dict): デフォルトのスタッフ情報。

    Returns:
        dict: 読み込まれたスタッフ情報。
    """
    all_data = _load_all_staff_data()
    current_ym_key = f"{year}-{month:02d}"

    # 当該月のデータがあればそれを返す
    if current_ym_key in all_data:
        return all_data[current_ym_key]

    # なければ前月のデータを試す
    prev_date = datetime(year, month, 1) - relativedelta(months=1)
    prev_ym_key = prev_date.strftime("%Y-%m")
    if prev_ym_key in all_data:
        return all_data[prev_ym_key]
        
    # それもなければデフォルトを返す
    return default_staff_data


def save_requests_data(requests_df, year, month):
    """指定された年月の休暇希望をJSONファイルに保存します。

    Args:
        requests_df (pd.DataFrame): 保存する休暇希望のDataFrame。
        year (int): 対象の年。
        month (int): 対象の月。
    """
    filename = os.path.join(REQUESTS_DIR, f"requests_{year}-{month:02d}.json")
    requests_list = requests_df.to_dict('records')
    with open(filename, 'w', encoding='utf-8') as f:
        json.dump(requests_list, f, ensure_ascii=False, indent=4)

def load_requests_data(year, month, default_requests_data):
    """指定された年月の休暇希望をJSONファイルから読み込みます。

    Args:
        year (int): 対象の年。
        month (int): 対象の月。
        default_requests_data (dict): デフォルトの休暇希望データ。

    Returns:
        dict: 読み込まれた休暇希望データ。
    """
    filename = os.path.join(REQUESTS_DIR, f"requests_{year}-{month:02d}.json")
    if os.path.exists(filename):
        with open(filename, 'r', encoding='utf-8') as f:
            try:
                requests_list = json.load(f)
            except json.JSONDecodeError:
                return default_requests_data
            
            requests_dict = {}
            for req in requests_list:
                day = int(req['日付'])
                if day not in requests_dict:
                    requests_dict[day] = {}
                requests_dict[day][req['氏名']] = req['種類']
            return requests_dict
    return default_requests_data

def save_generated_schedule(df, year, month):
    """生成された勤務表をタイムスタンプ付きのCSVファイルとして保存します。

    Args:
        df (pd.DataFrame): 保存する勤務表のDataFrame。
        year (int): 対象の年。
        month (int): 対象の月。
    """
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = os.path.join(SCHEDULES_DIR, f"schedule_{year}-{month:02d}_{timestamp}.csv")
    df.to_csv(filename, encoding='utf-8-sig')
    return filename

def get_generated_schedules(year, month):
    """指定された年月に生成された勤務表のリストを取得します。

    Args:
        year (int): 対象の年。
        month (int): 対象の月。

    Returns:
        list: 見つかったCSVファイルのパスのリスト。
    """
    search_path = os.path.join(SCHEDULES_DIR, f"schedule_{year}-{month:02d}_*.csv")
    return glob.glob(search_path)

def set_official_schedule(filepath, year, month):
    """指定されたファイルを公式の勤務表として設定（コピー）します。

    Args:
        filepath (str): 元となる勤務表ファイルのパス。
        year (int): 対象の年。
        month (int): 対象の月。
    """
    official_filename = os.path.join(OFFICIAL_DIR, f"official_schedule_{year}-{month:02d}.csv")
    pd.read_csv(filepath, index_col=0).to_csv(official_filename, encoding='utf-8-sig')

def get_official_schedule(year, month):
    """指定された年月の公式の勤務表を読み込みます。

    Args:
        year (int): 対象の年。
        month (int): 対象の月。

    Returns:
        pd.DataFrame or None: 公式の勤務表。存在しない場合はNone。
    """
    official_filename = os.path.join(OFFICIAL_DIR, f"official_schedule_{year}-{month:02d}.csv")
    if os.path.exists(official_filename):
        return pd.read_csv(official_filename, index_col=0)
    return None

def delete_generated_schedule(filepath):
    """指定された勤務表ログファイルを削除します。

    Args:
        filepath (str): 削除するファイルのパス。
    
    Returns:
        bool: 削除に成功した場合はTrue、それ以外はFalse。
    """
    try:
        if os.path.exists(filepath):
            os.remove(filepath)
            return True
        else:
            print(f"警告: ファイルが見つからなかったため、削除できませんでした: {filepath}")
            return False
    except Exception as e:
        print(f"ファイルの削除中にエラーが発生しました {filepath}: {e}")
        return False
