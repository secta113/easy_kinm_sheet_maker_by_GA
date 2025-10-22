import random
import numpy as np
import calendar
from deap import base, creator, tools

# --- GAの基本設定 (モジュール読み込み時に一度だけ実行) ---
creator.create("FitnessMin", base.Fitness, weights=(-1.0,))
creator.create("Individual", list, fitness=creator.FitnessMin)


def evaluate_shift(individual, initial_shift, staff_info, staff_list, min_veterans, year, month, requests_data):
    """シフト案（個体）を評価し、ペナルティスコアを計算します。

    スコアが0に近いほど、制約条件を満たした良いシフトと評価されます。
    各違反項目に対して、定められたペナルティを加算します。

    Args:
        individual (list[int]): 評価対象の個体（0と1のリスト）。
        initial_shift (numpy.ndarray): 固定休が反映された初期シフト。
        staff_info (list[dict]): スタッフの情報リスト。
        staff_list (list[str]): スタッフ名のリスト。
        min_veterans (int): 最低出勤ベテラン人数。
        year (int): 対象の年。
        month (int): 対象の月。
        requests_data (dict): 休暇申請データ。

    Returns:
        tuple[float,]: 計算されたペナルティスコアを含むタプル。
    """
    num_staff, num_days = initial_shift.shape
    
    shift = initial_shift.copy()
    shift[shift == -1] = individual

    penalty = 0

    # 1.【重大】最低出勤ベテラン人数
    for day in range(num_days):
        date = day + 1
        if calendar.weekday(year, month, date) == 3: continue
        veterans_on_duty = sum(1 for i, s in enumerate(staff_info) if s["status"] == "ベテラン" and shift[i, day] == 1)
        if veterans_on_duty < min_veterans:
            penalty += 10000

    # 2.【重大】4連勤以上
    for i in range(num_staff):
        consecutive_work = 0
        for day in range(num_days):
            if shift[i, day] == 1:
                consecutive_work += 1
            else:
                consecutive_work = 0
            if consecutive_work >= 4:
                penalty += 10000 * (consecutive_work - 3)

    # 3.【中】希望休（重み付けあり）
    for day_num, req_info in requests_data.items():
        day_idx = day_num - 1
        for staff_name, req_type in req_info.items():
            staff_idx = staff_list.index(staff_name)
            if shift[staff_idx, day_idx] == 1:
                if req_type == "希1": penalty += 500
                elif req_type == "希2": penalty += 100
                elif req_type == "希3": penalty += 50
                elif req_type == "希4": penalty += 25

    # 4.【中】月間出勤日数の公平性
    total_work_days = np.sum(shift)
    if total_work_days > 0:
        avg_work_days = total_work_days / num_staff
        allowed_diff = avg_work_days * 0.05
        for i in range(num_staff):
            staff_work_days = np.sum(shift[i, :])
            diff = abs(staff_work_days - avg_work_days)
            if diff > allowed_diff:
                penalty += 100 * (diff - allowed_diff)

    # 5.【中】3日以上の連続休日
    for i in range(num_staff):
        consecutive_off = 0
        for day in range(num_days):
            if shift[i, day] == 0:
                consecutive_off += 1
            else:
                consecutive_off = 0
            if consecutive_off >= 3:
                penalty += 20 * (consecutive_off - 2)

    # 6.【中】週末出勤の公平性
    weekend_work_counts = [0] * num_staff
    for day in range(num_days):
        weekday = calendar.weekday(year, month, day + 1)
        if weekday == 5 or weekday == 6:
            for i in range(num_staff):
                if shift[i, day] == 1:
                    weekend_work_counts[i] += 1
    if sum(weekend_work_counts) > 0:
        avg_weekend_work = np.mean(weekend_work_counts)
        for count in weekend_work_counts:
            if abs(count - avg_weekend_work) > 1:
                 penalty += 50 * (abs(count - avg_weekend_work) - 1)

    # 7.【軽微】3連勤
    for i in range(num_staff):
        padded_shift = np.pad(shift[i, :], 1, 'constant', constant_values=0)
        for day in range(len(padded_shift) - 3):
            if np.array_equal(padded_shift[day:day+5], [0, 1, 1, 1, 0]):
                penalty += 1

    return (penalty,)

def setup_ga(initial_shift, staff_info, staff_list, min_veterans, year, month, requests_data):
    """遺伝的アルゴリズムのためのDEAPツールボックスをセットアップします。

    評価、交叉、突然変異、選択などの遺伝的アルゴリズムの操作を登録します。

    Args:
        initial_shift (numpy.ndarray): 固定休が反映された初期シフト。
        staff_info (list[dict]): スタッフの情報リスト。
        staff_list (list[str]): スタッフ名のリスト。
        min_veterans (int): 最低出勤ベテラン人数。
        year (int): 対象の年。
        month (int): 対象の月。
        requests_data (dict): 休暇申請データ。

    Returns:
        deap.base.Toolbox: セットアップ済みのツールボックス。
    """
    toolbox = base.Toolbox()
    toolbox.register("attr_bool", random.randint, 0, 1)
    num_genes = np.count_nonzero(initial_shift == -1)
    toolbox.register("individual", tools.initRepeat, creator.Individual, toolbox.attr_bool, n=num_genes)
    toolbox.register("population", tools.initRepeat, list, toolbox.individual)
    toolbox.register("evaluate", evaluate_shift, 
                     initial_shift=initial_shift, 
                     staff_info=list(staff_info.values()),
                     staff_list=staff_list,
                     min_veterans=min_veterans,
                     year=year,
                     month=month,
                     requests_data=requests_data)
    toolbox.register("mate", tools.cxTwoPoint)
    toolbox.register("mutate", tools.mutFlipBit, indpb=0.05)
    toolbox.register("select", tools.selTournament, tournsize=3)
    return toolbox

def run_ga_loop(pop, toolbox, cxpb, mutpb, ngen, target_score, stagnation_limit=None, stage_name=""):
    """GAのメインループを実行するヘルパー関数。

    世代を進化させ、終了条件（目標スコア、停滞）を監視します。
    停滞が検出された場合は、変動を誘発します。

    Args:
        pop (list): 個体の集団（リスト形式）。
        toolbox (deap.base.Toolbox): GAのオペレーター（操作）を含むツールボックス。
        cxpb (float): 2つの個体を交叉させる確率。
        mutpb (float): 個体を突然変異させる確率。
        ngen (int): 実行する世代数。
        target_score (float): 進化を停止させる目標フィットネススコア。
        stagnation_limit (int, optional): 適応的突然変異を発動させる、改善のない世代数。
            デフォルトはNone。
        stage_name (str, optional): ログ出力用の現在の最適化ステージ名。
            デフォルトは""。

    Returns:
        tuple: 最終的な集団、殿堂入りオブジェクト、ログ記録のタプル。
    """
    hof = tools.HallOfFame(1)
    stats = tools.Statistics(lambda ind: ind.fitness.values)
    stats.register("avg", np.mean)
    stats.register("min", np.min)
    
    log_records = [] 

    last_gen_best_score = float('inf')
    stagnation_counter = 0

    fitnesses = toolbox.map(toolbox.evaluate, pop)
    for ind, fit in zip(pop, fitnesses):
        ind.fitness.values = fit
    
    hof.update(pop)
    record = stats.compile(pop)
    log_message = f"{stage_name} 世代 0: 最小={record['min']:.2f}, 平均={record['avg']:.2f}"
    print(log_message) # コンソール出力
    log_records.append(log_message)
    last_gen_best_score = record['min']

    for g in range(1, ngen + 1):
        offspring = toolbox.select(pop, len(pop))
        offspring = list(map(toolbox.clone, offspring))

        for child1, child2 in zip(offspring[::2], offspring[1::2]):
            if random.random() < cxpb:
                toolbox.mate(child1, child2)
                del child1.fitness.values
        
        for mutant in offspring:
            if random.random() < mutpb:
                toolbox.mutate(mutant)
                del mutant.fitness.values
        
        invalid_ind = [ind for ind in offspring if not ind.fitness.valid]
        fitnesses = toolbox.map(toolbox.evaluate, invalid_ind)
        for ind, fit in zip(invalid_ind, fitnesses):
            ind.fitness.values = fit
        
        pop[:] = offspring
        hof.update(pop)
        record = stats.compile(pop)
        log_message = f"{stage_name} 世代 {g}: 最小={record['min']:.2f}, 平均={record['avg']:.2f}"
        print(log_message) # コンソール出力
        log_records.append(log_message)

        if hof[0].fitness.values[0] <= target_score:
            log_message_end = f"\n{stage_name} 目標スコア {target_score} に到達したため、計算を終了します。"
            print(log_message_end) # コンソール出力
            log_records.append(log_message_end)
            break
        
        current_gen_best_score = record['min']
        if stagnation_limit is not None:
            if current_gen_best_score < last_gen_best_score:
                last_gen_best_score = current_gen_best_score
                stagnation_counter = 0
            else:
                stagnation_counter += 1
            
            if stagnation_counter >= stagnation_limit:
                log_message_stagnation = f"\n--- {stage_name} {stagnation_limit}世代改善なし。変動を誘発します！ ---"
                print(log_message_stagnation) # コンソール出力
                log_records.append(log_message_stagnation)
                
                for i in range(len(pop)):
                    if pop[i] != hof[0]:
                        tools.mutFlipBit(pop[i], indpb=0.25)
                        del pop[i].fitness.values
                
                stagnation_counter = 0
                invalid_ind = [ind for ind in pop if not ind.fitness.valid]
                fitnesses = toolbox.map(toolbox.evaluate, invalid_ind)
                for ind, fit in zip(invalid_ind, fitnesses):
                    ind.fitness.values = fit
                hof.update(pop)
                record = stats.compile(pop)
                log_message_after = f"{stage_name} 変動誘発後: 最小={record['min']:.2f}, 平均={record['avg']:.2f}"
                print(log_message_after) # コンソール出力
                log_records.append(log_message_after)
                last_gen_best_score = record['min']
    else:
        log_message_end_ngen = f"\n{stage_name} 最大世代数 {ngen} に到達したため、計算を終了します。"
        print(log_message_end_ngen) # コンソール出力
        log_records.append(log_message_end_ngen)
    
    return pop, hof, log_records

def induce_variation_for_next_stage(toolbox, best_individual, pop_size, mutation_prob):
    """次のステージのために、最良個体を元に変動を加えた新しい集団を生成します。

    最良個体をコピーし、そのコピーに対して突然変異を適用することで、
    局所最適解からの脱出を試みます。

    Args:
        toolbox (deap.base.Toolbox): GAオペレータを含むツールボックス。
        best_individual (deap.creator.Individual): 前ステージの最良個体。
        pop_size (int): 生成する新しい集団のサイズ。
        mutation_prob (float): 新しい個体に対する突然変異の確率。

    Returns:
        tuple[list, str]: 次のステージのための新しい集団と、ログメッセージ。
    """
    log_message = f"最良個体を元に、突然変異率 {mutation_prob:.2f} で新しい集団を生成します。"
    print(log_message) # コンソール出力
    new_pop = [toolbox.clone(best_individual) for _ in range(pop_size)]
    for i in range(1, len(new_pop)):
        tools.mutFlipBit(new_pop[i], indpb=mutation_prob)
        del new_pop[i].fitness.values
    return new_pop, log_message
