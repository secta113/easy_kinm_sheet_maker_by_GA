# --- 1. 設定項目 ---
CONFIG = {
    "target_year": 2025,
    "target_month": 8,
    "min_veterans_on_duty": 3,
    "staff_data": {
        # 【修正】キーを "ステータス" から "status" に統一
        "Aさん": {"status": "ベテラン"},
        "Bさん": {"status": "ベテラン"},
        "Cさん": {"status": "ベテラン"},
        "Dさん": {"status": "ベテラン"},
        "Eさん": {"status": "ベテラン"},
    },
    "requests_data": {
        # 日付: {"氏名": "種類"}  種類: "有", "希1", "希2", "希3"
        1: {"Aさん": "有"},
        2: {"Bさん": "希1"},
        3: {"Cさん": "希1"},
        4: {"Dさん": "希1"},
        5: {"Eさん": "希1"},
        8: {"Aさん": "希1"},
        9: {"Bさん": "希2"},
        11: {"Cさん": "希2"},
        12: {"Dさん": "希2"},
        13: {"Eさん": "希2"},
        15: {"Aさん": "希2"},
        16: {"Bさん": "希3"},
        18: {"Cさん": "希3"},
        19: {"Dさん": "希3"},
        20: {"Eさん": "希3"},
        22: {"Aさん": "希3"}, 
    }
}

# --- GAパラメータ ---
GA_PARAMS = {
    "POP_SIZE": 300,
    "CXPB": 0.6,
    "MUTPB": 0.3,
    "STAGE1_MAX_GEN": 1000,
    "STAGE1_TARGET_SCORE": 0,
    "STAGE1_STAGNATION": 75,
    "STAGE2_THRESHOLD": 200,
    "STAGE2_MAX_GEN": 300,
    "STAGE2_TARGET_SCORE": 0,
    "STAGE2_MUTATION_PROB": 0.15,
}
