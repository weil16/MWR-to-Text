import numpy as np
import pandas as pd
from typing import List, Tuple, Dict, Union

# 温度数据列名定义（符合命名规则）
SKIN_COLUMNS = [f"L{i} sk" for i in range(10)] + [f"R{i} sk" for i in range(10)]
DEPTH_COLUMNS = [f"L{i} int" for i in range(10)] + [f"R{i} int" for i in range(10)]
CONTROL_SKIN = ("T1 sk", "T2 sk")
CONTROL_DEPTH = ("T1 int", "T2 int")

def read_temperature_data(df: pd.DataFrame,
                         skin_cols: Union[List[str], List[int]] = None,
                         depth_cols: Union[List[str], List[int]] = None) -> Dict[str, any]:
    """从DataFrame中读取温度数据"""
    if skin_cols is None:
        skin_cols = SKIN_COLUMNS
    if depth_cols is None:
        depth_cols = DEPTH_COLUMNS
    
    # 初始化列表存储所有样本
    left_skins, right_skins = [], []
    left_depths, right_depths = [], []
    
    # 遍历每一行数据
    for _, row in df.iterrows():
        # 处理表皮温度列 (保持一维数组)
        left_skins.append(row[skin_cols[:10]].values)
        right_skins.append(row[skin_cols[10:20]].values)
        
        # 处理内部温度列 (保持一维数组)
        left_depths.append(row[depth_cols[:10]].values)
        right_depths.append(row[depth_cols[10:20]].values)
    
    return {
        "left_skins": left_skins,  # 列表包含多个一维数组
        "right_skins": right_skins,
        "left_depths": left_depths,
        "right_depths": right_depths
    }

def extract_asymmetry_features(left_skin: np.ndarray, right_skin: np.ndarray) -> Dict[str, float]:
    """提取两侧乳腺温度不对称性特征(表皮)"""
    results = {}
    
    # 1. 对应点温度差绝对值 |L_i sk - R_i sk| (测量点1-8)
    point_differences = np.abs(left_skin[1:9] - right_skin[1:9])
    for i, diff in enumerate(point_differences):
        results[f"point_asymmetry_{i}"] = diff
    
    # 2. 温度差分散度 ∑(Δt_i - t̄)² (测量点0-8)
    delta_t = left_skin[:9] - right_skin[:9]
    t_mean = np.mean(delta_t)
    dispersion = np.sum((delta_t - t_mean) ** 2)
    results["dispersion"] = dispersion
    
    # 3. 乳头温度与相邻点平均值的差值 L0 - (L_i + L_(i%8+1))/2 (测量点1-8)
    for i in range(1, 9):
        neighbor_idx = (i % 8) + 1
        neighbor_avg = (left_skin[i] + left_skin[neighbor_idx]) / 2
        results[f"nipple_neighbor_diff_{i}"] = left_skin[0] - neighbor_avg
    
    # 4. 左右乳腺镜像点均方根差 √[∑(L_i - R_i)²/9] (测量点0-8)
    rmse_diff = np.sqrt(np.sum((left_skin[:9] - right_skin[:9]) ** 2) / 9)
    results["rmse_asymmetry"] = rmse_diff
    
    # 5. 左右乳腺相同子区域平均差 |(L0+L_i+L_(i%8+1))/3 - (R0+R_i+R_(i%8+1))/3| (测量点1-8)
    for i in range(1, 9):
        neighbor_idx = (i % 8) + 1
        left_sub = (left_skin[0] + left_skin[i] + left_skin[neighbor_idx]) / 3
        right_sub = (right_skin[0] + right_skin[i] + right_skin[neighbor_idx]) / 3
        results[f"subregion_asymmetry_{i}"] = np.abs(left_sub - right_sub)
    
    # 6. 左右乳腺标准差差异 |σ_L - σ_R| (测量点1-8)
    def calc_std(temp):
        selected = temp[1:9]
        temp_avg = np.mean(selected)
        return np.sqrt(np.sum((selected - temp_avg) ** 2) / 8)
    
    left_std = calc_std(left_skin)
    right_std = calc_std(right_skin)
    results["std_difference"] = np.abs(left_std - right_std)
    
    return results

def extract_dispersion_features(skin_temp: np.ndarray) -> Dict[str, float]:
    """提取单个腺体温度离散程度特征(表皮)"""
    results = {}

    # 1. 单个腺体所有点的标准差 σ = √[∑(t_i - t̄)²/9] (测量点0-8)
    temp_avg = np.mean(skin_temp[:9])
    std_dev = np.sqrt(np.sum((skin_temp[:9] - temp_avg) ** 2) / 9)
    results["gland_standard_deviation"] = std_dev
    
    # 2. 单个点与腺体平均值的温度变化 t̄ - t_i (测量点0-8)
    for i, temp in enumerate(skin_temp[:9]):
        results[f"point_variation_{i}"] = temp_avg - temp
    
    # 3. 三点邻域与腺体平均值的温度变化 (t_i + t_(i%8+1) + t_((i+1)%8+1))/3 - t̄ (测量点0-8) (公式有问题)
    for i in range(9):
        neighbors = [skin_temp[i], skin_temp[(i % 8) + 1], skin_temp[((i + 1) % 8) + 1]]
        neighbor_avg = np.mean(neighbors)
        results[f"neighborhood_variation_{i}"] = neighbor_avg - temp_avg
    
    return results

def extract_nipple_features(skin_temp: np.ndarray) -> Dict[str, float]:
    """提取乳头异常高温特征(表皮)"""
    results = {}
    
    # 1. 乳头温度与腺体平均温度的差值 L0 - (∑L_i)/8 (i=1-8) (测量点1-8)
    gland_avg = np.mean(skin_temp[1:9])
    results["nipple_gland_difference"] = skin_temp[0] - gland_avg
    
    # 2. 乳头温度与腺体各点温度的差值 L0 - L_i (i=1-8) (测量点1-8)
    for i in range(1, 9):
        results[f"nipple_point_diff_{i}"] = skin_temp[0] - skin_temp[i]
    
    return results

def extract_depth_features(skin_temp: np.ndarray, depth_temp: np.ndarray) -> Dict[str, float]:
    """提取皮肤与内部温度关系特征"""
    results = {}
    # 相同点皮肤与深度温度差 L_i int - L_i sk (测量点0-8)
    for i in range(len(skin_temp) - 1):
        results[f"depth_surface_diff_{i}"] = depth_temp[i] - skin_temp[i]
    return results

def normalize_temperature(temps: np.ndarray, control_points: Tuple[float, float]) -> np.ndarray:
    """基于控制点对温度数据进行归一化"""
    t1, t2 = control_points
    return (temps - t1) / (t2 - t1) * 100 if (t2 - t1) != 0 else temps

def extract_features_for_row(left_skin: np.ndarray, right_skin: np.ndarray,
                           left_depth: np.ndarray, right_depth: np.ndarray,
                           control_skin: Tuple[float, float],
                           control_depth: Tuple[float, float]) -> Dict[str, float]:
    """为单行数据提取所有特征"""
    # 归一化温度数据
    norm_left_skin = normalize_temperature(left_skin, control_skin)
    norm_right_skin = normalize_temperature(right_skin, control_skin)
    norm_left_depth = normalize_temperature(left_depth, control_depth)
    norm_right_depth = normalize_temperature(right_depth, control_depth)
    
    # 提取各类特征并直接合并
    features = {}
    features.update(extract_asymmetry_features(norm_left_skin, norm_right_skin))
    features.update({"left_"+k:v for k,v in extract_dispersion_features(norm_left_skin).items()})
    features.update({"right_"+k:v for k,v in extract_dispersion_features(norm_right_skin).items()})
    features.update({"left_"+k:v for k,v in extract_nipple_features(norm_left_skin).items()})
    features.update({"right_"+k:v for k,v in extract_nipple_features(norm_right_skin).items()})
    features.update({"left_"+k:v for k,v in extract_depth_features(norm_left_skin, norm_left_depth).items()})
    features.update({"right_"+k:v for k,v in extract_depth_features(norm_right_skin, norm_right_depth).items()})
    
    return features

def process_csv_with_features(input_file: str, output_file: str,
                             skin_cols: Union[List[str], List[int]] = None,
                             depth_cols: Union[List[str], List[int]] = None,
                             control_skin_cols: Tuple[str, str] = ("T1_sk", "T2_sk"),
                             control_depth_cols: Tuple[str, str] = ("T1_int", "T2_int")) -> None:
    """处理CSV文件, 添加特征列并保存"""
    # 读取CSV文件
    df = pd.read_csv(input_file)
    
    # 确保包含参考温度列
    if control_skin_cols[0] in df.columns and control_skin_cols[1] in df.columns:
        control_skin = (df[control_skin_cols[0]].iloc[0], df[control_skin_cols[1]].iloc[0])
    else:
        control_skin = (20.0, 27.0)  # 默认参考温度
    
    if control_depth_cols[0] in df.columns and control_depth_cols[1] in df.columns:
        control_depth = (df[control_depth_cols[0]].iloc[0], df[control_depth_cols[1]].iloc[0])
    else:
        control_depth = (20.0, 27.0)  # 默认参考温度
    
    # 读取温度数据
    data = read_temperature_data(df, skin_cols, depth_cols)
    
    # 为每一行提取特征
    all_features = []
    for i in range(len(df)):
        row_features = extract_features_for_row(
            data["left_skins"][i], data["right_skins"][i],
            data["left_depths"][i], data["right_depths"][i],
            control_skin, control_depth
        )
        all_features.append(row_features)

    # 将特征转换为DataFrame
    features_df = pd.DataFrame(all_features)
    import pdb;pdb.set_trace()
    # 拼接原始数据和特征
    result_df = pd.concat([df, features_df], axis=1)
    
    # 保存为新CSV
    result_df.to_csv(output_file, index=False)
    print(f"已成功将特征拼接到新CSV文件: {output_file}")

# 示例用法
if __name__ == "__main__":
    input_csv = "F:/T5_fintune_set/mwr_simple_filtered_processed_new_cls.csv"
    output_csv = "F:/T5_fintune_set/mwr_simple_filtered_processed_new_cls_skin_extract.csv"
    
    process_csv_with_features(input_csv, output_csv)