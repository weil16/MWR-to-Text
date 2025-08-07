import pandas as pd
from tqdm import tqdm

data_add = 'F:/T5_fintune_set/mwr_simple_filtered.csv'
data = pd.read_csv(data_add)
data = data.dropna()

feature_cols = [col for col in data.columns if col.endswith('int') or col.endswith('sk')]
features = data[feature_cols]

for i in tqdm(range(len(data))):
    sub_data = data.iloc[i].copy()
    sub_data['Conclusion Filterd'] = sub_data['Conclusion Filterd'].lstrip()
    sub_data['Conclusion Filterd'] = list(sub_data['Conclusion Filterd'])
    sub_data['Conclusion Filterd'][0] = sub_data['Conclusion Filterd'][0].lower()
    sub_data['Conclusion Filterd'] = ''.join(sub_data['Conclusion Filterd'])
    try:
        orin_data = sub_data['Conclusion Filterd'].split(':')[1].lstrip()
    except:
        orin_data = sub_data['Conclusion Filterd']
    if sub_data['r:Th'] == 0:
        sub_data['Conclusion Filterd'] = 'There is no change between two glands, ' + orin_data
    elif sub_data['r:Th'] == 1:
        sub_data['Conclusion Filterd'] = 'The temperature on the surface is moderately elevated, ' + orin_data
    elif sub_data['r:Th'] == 2:
        sub_data['Conclusion Filterd'] = 'Temperature of the surface and depth is all moderately elevated, ' + orin_data
    elif sub_data['r:Th'] == 3:
        sub_data['Conclusion Filterd'] = 'Moderately elevated surface and deep breast temperatures may indicate a mild abnormality, ' + orin_data
    elif sub_data['r:Th'] == 4:
        sub_data['Conclusion Filterd'] = 'Elevated surface and deep breast temperatures with localized asymmetry suggest a potential abnormality, ' + orin_data
    elif sub_data['r:Th'] == 5:
        sub_data['Conclusion Filterd'] = 'Markedly elevated surface and deep breast temperatures with pronounced asymmetry suggest a significant abnormality, ' + orin_data
    data.iloc[i] = sub_data
data.to_csv('F:/T5_fintune_set/mwr_reg.csv')