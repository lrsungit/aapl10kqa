import json
import pandas as pd


def main():
    json_path = r'd:\项目\技术挑战\aapl_10k.json'

    # 1. 读入整个 JSON
    with open(json_path, 'r', encoding='utf-8') as f:
        obj = json.load(f)

    print(obj.keys())

    # 2. 取出唯一的顶层 key
    top_key = list(obj.keys())[0]   # 假设真的只有一个 key
    data_list = obj[top_key]        # 应该是一个由字典组成的列表

    # 3. 转成 DataFrame
    df = pd.DataFrame(data_list)

    # 4. 简单看一下结果
    print("顶层 key:", top_key)
    print("行数、列数:", df.shape)
    print("列名:")
    print(df.columns.tolist())
    print("\n前 5 行数据:")
    print(df.head())

    print(df.section_title.drop_duplicates().tolist())
    # df.to_csv("aapl_10k.csv",index=False)
    print(df[df.section_title=="Item 1B Unresolved Staff Comments"].section_text.values)
    # 无用 section_title Item 11
if __name__ == '__main__':
    main()
