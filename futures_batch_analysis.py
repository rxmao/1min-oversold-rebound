#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
期货合约批量超跌反弹分析系统 - 主程序
完整独立版本，可直接运行

使用方法:
    python futures_batch_analysis.py
    
或后台运行:
    nohup python futures_batch_analysis.py > analysis.log 2>&1 &
    tail -f analysis.log  # 查看进度
"""

import pandas as pd
import numpy as np
import os
import glob
from datetime import datetime
import warnings
import json
import shutil
warnings.filterwarnings('ignore')

# ==================== 配置参数 ====================
# 数据路径 - 修改为你的实际路径
DATA_BASE_PATH = '/root/private_data/data/mrx/licai/data/future_1m_2000501_202509/全合约_1m_05-2506'

# 选择要分析的交易所 - 可以只选择部分
EXCHANGES = ['CFFEX', 'CZCE', 'DCE']  # 全部分析
# EXCHANGES = ['CFFEX']  # 只分析中金所

# 筛选品种 - 留空表示分析所有品种
#SELECTED_VARIETIES = []  # 分析所有品种
SELECTED_VARIETIES = ['IM','JM']  # 只分析指定品种

# 数据质量控制
MIN_BARS = 100  # 最少K线数量

# 超跌信号阈值
BIAS24_OVERSOLD = -1.0
BIAS60_OVERSOLD = -1.5
RSI_OVERSOLD = 30
KDJ_OVERSOLD = 20
WR_OVERSOLD = 80
VOLUME_SHRINK = 0.8
OVERSOLD_SCORE_THRESHOLD = 5

# 输出目录
OUTPUT_DIR = './futures_analysis_results'
OUTPUTS_DIR = './outputs/futures_analysis'

# ==================== 核心类 ====================

class FuturesOversoldAnalyzer:
    """期货超跌分析器"""
    
    def __init__(self, base_path):
        self.base_path = base_path
        self.results = []
        self.variety_summary = {}
        
    def calculate_indicators(self, df):
        """计算技术指标"""
        try:
            if 'bob' in df.columns:
                df['datetime'] = pd.to_datetime(df['bob'])
                df = df.sort_values('datetime').reset_index(drop=True)
            
            # 移动平均线
            for period in [5, 6, 10, 12, 20, 24, 60]:
                df[f'MA{period}'] = df['close'].rolling(window=period).mean()
            
            # 乖离率
            for period in [6, 12, 24, 60]:
                df[f'BIAS{period}'] = ((df['close'] - df[f'MA{period}']) / df[f'MA{period}'] * 100)
            
            # 布林带
            period = 20
            df['BOLL_MID'] = df['close'].rolling(window=period).mean()
            df['BOLL_STD'] = df['close'].rolling(window=period).std()
            df['BOLL_UPPER'] = df['BOLL_MID'] + 2 * df['BOLL_STD']
            df['BOLL_LOWER'] = df['BOLL_MID'] - 2 * df['BOLL_STD']
            
            # RSI
            def calc_rsi(data, period=14):
                delta = data.diff()
                gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
                loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
                rs = gain / loss
                rsi = 100 - (100 / (1 + rs))
                return rsi
            
            df['RSI6'] = calc_rsi(df['close'], 6)
            df['RSI14'] = calc_rsi(df['close'], 14)
            
            # KDJ
            def calc_kdj(df, period=9):
                low_list = df['low'].rolling(window=period).min()
                high_list = df['high'].rolling(window=period).max()
                rsv = (df['close'] - low_list) / (high_list - low_list) * 100
                k = rsv.ewm(com=2).mean()
                d = k.ewm(com=2).mean()
                j = 3 * k - 2 * d
                return k, d, j
            
            df['K'], df['D'], df['J'] = calc_kdj(df, period=9)
            
            # 威廉指标
            def calc_williams(df, period=14):
                high_max = df['high'].rolling(window=period).max()
                low_min = df['low'].rolling(window=period).min()
                wr = (high_max - df['close']) / (high_max - low_min) * 100
                return wr
            
            df['WR14'] = calc_williams(df, 14)
            
            # 价格速度和加速度
            df['price_change'] = df['close'].diff()
            df['price_velocity'] = df['price_change'].rolling(window=5).mean()
            df['price_acceleration'] = df['price_velocity'].diff()
            
            # 成交量
            if 'volume' in df.columns:
                df['volume_ma5'] = df['volume'].rolling(window=5).mean()
                df['volume_ratio'] = df['volume'] / df['volume_ma5']
            else:
                df['volume_ratio'] = 1
            
            return df
            
        except Exception as e:
            print(f"    ✗ 指标计算错误: {str(e)}")
            return None
    
    def identify_oversold(self, df):
        """识别超跌信号"""
        try:
            conditions = pd.DataFrame(index=df.index)
            
            conditions['bias_oversold'] = (
                (df['BIAS24'] < BIAS24_OVERSOLD) | (df['BIAS60'] < BIAS60_OVERSOLD)
            )
            conditions['rsi_oversold'] = (
                (df['RSI6'] < RSI_OVERSOLD) | (df['RSI14'] < RSI_OVERSOLD)
            )
            conditions['kdj_oversold'] = (
                (df['K'] < KDJ_OVERSOLD) & (df['D'] < KDJ_OVERSOLD)
            )
            conditions['wr_oversold'] = df['WR14'] > WR_OVERSOLD
            conditions['boll_oversold'] = df['close'] <= df['BOLL_LOWER']
            conditions['deceleration'] = (
                (df['price_velocity'] < 0) & (df['price_acceleration'] > 0)
            )
            conditions['volume_shrink'] = df['volume_ratio'] < VOLUME_SHRINK
            
            df['oversold_score'] = conditions.sum(axis=1)
            
            return df
            
        except Exception as e:
            print(f"    ✗ 超跌识别错误: {str(e)}")
            return None
    
    def analyze_contract(self, file_path):
        """分析单个合约"""
        try:
            df = pd.read_csv(file_path)
            
            if len(df) < MIN_BARS:
                return None
            
            df = self.calculate_indicators(df)
            if df is None:
                return None
            
            df = self.identify_oversold(df)
            if df is None:
                return None
            
            oversold_signals = df[df['oversold_score'] >= OVERSOLD_SCORE_THRESHOLD]
            extreme_oversold = df[df['oversold_score'] >= 6]
            
            bias24_min = df['BIAS24'].min()
            bias24_min_idx = df['BIAS24'].idxmin()
            
            rebound_5min = None
            rebound_10min = None
            if pd.notna(bias24_min_idx) and bias24_min_idx + 10 < len(df):
                entry_price = df.loc[bias24_min_idx, 'close']
                rebound_5min = (df.loc[bias24_min_idx+5, 'close'] / entry_price - 1) * 100
                rebound_10min = (df.loc[bias24_min_idx+10, 'close'] / entry_price - 1) * 100
            
            rsi14_min = df['RSI14'].min()
            
            result = {
                'file_path': file_path,
                'contract': os.path.basename(file_path).replace('.csv', ''),
                'total_bars': len(df),
                'date_start': df['datetime'].min() if 'datetime' in df.columns else None,
                'date_end': df['datetime'].max() if 'datetime' in df.columns else None,
                'price_min': df['low'].min(),
                'price_max': df['high'].max(),
                'price_range_pct': (df['high'].max() - df['low'].min()) / df['low'].min() * 100,
                'oversold_signals_count': len(oversold_signals),
                'oversold_signals_pct': len(oversold_signals) / len(df) * 100,
                'extreme_oversold_count': len(extreme_oversold),
                'bias24_min': bias24_min,
                'bias24_min_date': df.loc[bias24_min_idx, 'datetime'] if pd.notna(bias24_min_idx) and 'datetime' in df.columns else None,
                'rebound_5min_pct': rebound_5min,
                'rebound_10min_pct': rebound_10min,
                'rsi14_min': rsi14_min,
                'avg_oversold_bias24': oversold_signals['BIAS24'].mean() if len(oversold_signals) > 0 else None,
                'avg_oversold_rsi14': oversold_signals['RSI14'].mean() if len(oversold_signals) > 0 else None,
                'avg_oversold_k': oversold_signals['K'].mean() if len(oversold_signals) > 0 else None,
            }
            
            return result
            
        except Exception as e:
            print(f"    ✗ 分析错误: {str(e)}")
            return None
    
    def scan_and_analyze(self):
        """扫描并分析所有合约"""
        print("="*80)
        print("期货合约批量超跌反弹分析系统")
        print("="*80)
        print(f"\n数据路径: {self.base_path}")
        print(f"分析交易所: {', '.join(EXCHANGES)}")
        if SELECTED_VARIETIES:
            print(f"筛选品种: {', '.join(SELECTED_VARIETIES)}")
        print("")
        
        for exchange in EXCHANGES:
            exchange_path = os.path.join(self.base_path, exchange)
            if not os.path.exists(exchange_path):
                print(f"⚠ 交易所目录不存在: {exchange}")
                continue
            
            print(f"\n{'='*80}")
            print(f"交易所: {exchange}")
            print(f"{'='*80}")
            
            varieties = [d for d in os.listdir(exchange_path) 
                        if os.path.isdir(os.path.join(exchange_path, d))]
            
            for variety in sorted(varieties):
                # 品种过滤
                if SELECTED_VARIETIES and variety not in SELECTED_VARIETIES:
                    continue
                
                variety_path = os.path.join(exchange_path, variety)
                print(f"\n  品种: {variety}")
                
                contract_files = sorted(glob.glob(os.path.join(variety_path, '*.csv')))
                print(f"    合约数量: {len(contract_files)}")
                
                variety_results = []
                
                for i, file_path in enumerate(contract_files):
                    contract_name = os.path.basename(file_path).replace('.csv', '')
                    
                    if (i + 1) % 10 == 0 or i == 0:
                        print(f"    进度: {i+1}/{len(contract_files)} - {contract_name}", end='\r')
                    
                    result = self.analyze_contract(file_path)
                    
                    if result:
                        result['exchange'] = exchange
                        result['variety'] = variety
                        self.results.append(result)
                        variety_results.append(result)
                
                print(f"    进度: {len(contract_files)}/{len(contract_files)} - 完成         ")
                
                if variety_results:
                    self.summarize_variety(exchange, variety, variety_results)
        
        print(f"\n{'='*80}")
        print("分析完成！")
        print(f"{'='*80}\n")
    
    def summarize_variety(self, exchange, variety, variety_results):
        """品种汇总统计"""
        df_variety = pd.DataFrame(variety_results)
        
        summary = {
            'exchange': exchange,
            'variety': variety,
            'total_contracts': len(variety_results),
            'total_bars': df_variety['total_bars'].sum(),
            'avg_bars_per_contract': df_variety['total_bars'].mean(),
            'total_oversold_signals': df_variety['oversold_signals_count'].sum(),
            'avg_oversold_pct': df_variety['oversold_signals_pct'].mean(),
            'total_extreme_oversold': df_variety['extreme_oversold_count'].sum(),
            'min_bias24': df_variety['bias24_min'].min(),
            'avg_bias24_min': df_variety['bias24_min'].mean(),
            'min_rsi14': df_variety['rsi14_min'].min(),
            'avg_rebound_5min': df_variety['rebound_5min_pct'].dropna().mean(),
            'avg_rebound_10min': df_variety['rebound_10min_pct'].dropna().mean(),
            'max_rebound_5min': df_variety['rebound_5min_pct'].max(),
            'max_rebound_10min': df_variety['rebound_10min_pct'].max(),
            'avg_price_range_pct': df_variety['price_range_pct'].mean(),
            'max_price_range_pct': df_variety['price_range_pct'].max(),
        }
        
        self.variety_summary[f"{exchange}_{variety}"] = summary
        
        print(f"    ✓ 汇总: {len(variety_results)}个合约, "
              f"{summary['total_oversold_signals']}个超跌信号 "
              f"(占比{summary['avg_oversold_pct']:.2f}%)")
    
    def generate_reports(self, output_dir=OUTPUT_DIR):
        """生成分析报告"""
        os.makedirs(output_dir, exist_ok=True)
        
        print(f"\n生成分析报告...")
        
        # 1. 所有合约详细结果
        if self.results:
            results_df = pd.DataFrame(self.results)
            results_file = os.path.join(output_dir, 'all_contracts_analysis.csv')
            results_df.to_csv(results_file, index=False, encoding='utf-8-sig')
            print(f"✓ 所有合约分析: {results_file}")
        
        # 2. 品种汇总
        if self.variety_summary:
            variety_df = pd.DataFrame(self.variety_summary.values())
            variety_file = os.path.join(output_dir, 'variety_summary.csv')
            variety_df.to_csv(variety_file, index=False, encoding='utf-8-sig')
            print(f"✓ 品种汇总: {variety_file}")
        
        # 3. 排名报告
        if self.results:
            self.generate_rankings(results_df, output_dir)
        
        # 4. 品种对比
        if self.variety_summary:
            self.generate_variety_comparison(variety_df, output_dir)
        
        # 5. JSON汇总
        summary_json = os.path.join(output_dir, 'analysis_summary.json')
        with open(summary_json, 'w', encoding='utf-8') as f:
            json.dump({
                'total_contracts': len(self.results),
                'total_varieties': len(self.variety_summary),
                'analysis_time': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                'variety_summary': self.variety_summary
            }, f, ensure_ascii=False, indent=2, default=str)
        print(f"✓ JSON汇总: {summary_json}")
        
        return output_dir
    
    def generate_rankings(self, results_df, output_dir):
        """生成排名报告"""
        # 超跌排名
        top_oversold = results_df.nlargest(20, 'oversold_signals_count')[
            ['exchange', 'variety', 'contract', 'oversold_signals_count', 
             'oversold_signals_pct', 'bias24_min', 'rebound_5min_pct']
        ]
        ranking_file = os.path.join(output_dir, 'top_oversold_contracts.csv')
        top_oversold.to_csv(ranking_file, index=False, encoding='utf-8-sig')
        print(f"✓ 超跌排名: {ranking_file}")
        
        # BIAS排名
        top_bias = results_df.nsmallest(20, 'bias24_min')[
            ['exchange', 'variety', 'contract', 'bias24_min', 
             'rebound_5min_pct', 'rebound_10min_pct', 'oversold_signals_count']
        ]
        bias_file = os.path.join(output_dir, 'top_extreme_bias.csv')
        top_bias.to_csv(bias_file, index=False, encoding='utf-8-sig')
        print(f"✓ 极端BIAS: {bias_file}")
        
        # 反弹排名
        valid_rebound = results_df.dropna(subset=['rebound_5min_pct'])
        if len(valid_rebound) > 0:
            top_rebound = valid_rebound.nlargest(20, 'rebound_5min_pct')[
                ['exchange', 'variety', 'contract', 'bias24_min', 
                 'rebound_5min_pct', 'rebound_10min_pct']
            ]
            rebound_file = os.path.join(output_dir, 'top_rebounds.csv')
            top_rebound.to_csv(rebound_file, index=False, encoding='utf-8-sig')
            print(f"✓ 最强反弹: {rebound_file}")
    
    def generate_variety_comparison(self, variety_df, output_dir):
        """生成品种对比报告"""
        exchanges = variety_df['exchange'].unique()
        
        for exchange in exchanges:
            exchange_data = variety_df[variety_df['exchange'] == exchange].copy()
            exchange_data = exchange_data.sort_values('avg_oversold_pct', ascending=False)
            
            exchange_file = os.path.join(output_dir, f'{exchange}_varieties_comparison.csv')
            exchange_data.to_csv(exchange_file, index=False, encoding='utf-8-sig')
            print(f"✓ {exchange}品种对比: {exchange_file}")
        
        # 文本报告
        self.generate_text_report(variety_df, output_dir)
    
    def generate_text_report(self, variety_df, output_dir):
        """生成文本分析报告"""
        report_file = os.path.join(output_dir, 'analysis_report.txt')
        
        with open(report_file, 'w', encoding='utf-8') as f:
            f.write("="*80 + "\n")
            f.write("期货合约超跌反弹批量分析报告\n")
            f.write("="*80 + "\n\n")
            
            f.write(f"分析时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"分析合约总数: {len(self.results)}\n")
            f.write(f"分析品种总数: {len(self.variety_summary)}\n\n")
            
            f.write("="*80 + "\n")
            f.write("各交易所品种超跌特征汇总\n")
            f.write("="*80 + "\n\n")
            
            for exchange in variety_df['exchange'].unique():
                f.write(f"\n【{exchange}】\n")
                f.write("-"*80 + "\n")
                
                exchange_data = variety_df[variety_df['exchange'] == exchange]
                
                for _, row in exchange_data.iterrows():
                    f.write(f"\n品种: {row['variety']}\n")
                    f.write(f"  合约数: {row['total_contracts']}\n")
                    f.write(f"  超跌信号: {row['total_oversold_signals']}\n")
                    f.write(f"  超跌占比: {row['avg_oversold_pct']:.2f}%\n")
                    f.write(f"  最低BIAS24: {row['min_bias24']:.3f}%\n")
                    if pd.notna(row['avg_rebound_5min']):
                        f.write(f"  平均5分钟反弹: {row['avg_rebound_5min']:.2f}%\n")
        
        print(f"✓ 文本报告: {report_file}")


def main():
    """主函数"""
    # 检查数据路径
    if not os.path.exists(DATA_BASE_PATH):
        print(f"❌ 错误: 数据路径不存在")
        print(f"路径: {DATA_BASE_PATH}")
        print("\n请修改脚本开头的 DATA_BASE_PATH 变量")
        return
    
    # 创建分析器
    analyzer = FuturesOversoldAnalyzer(DATA_BASE_PATH)
    
    # 扫描并分析
    start_time = datetime.now()
    analyzer.scan_and_analyze()
    
    # 生成报告
    output_dir = analyzer.generate_reports()
    
    # 复制到outputs目录
    if os.path.exists(OUTPUTS_DIR):
        os.makedirs(OUTPUTS_DIR, exist_ok=True)
        for file in os.listdir(output_dir):
            src = os.path.join(output_dir, file)
            dst = os.path.join(OUTPUTS_DIR, file)
            shutil.copy2(src, dst)
        print(f"\n✓ 结果已复制到: {OUTPUTS_DIR}")
    
    end_time = datetime.now()
    elapsed = end_time - start_time
    
    print(f"\n{'='*80}")
    print(f"所有结果已保存至: {output_dir}")
    print(f"共分析 {len(analyzer.results)} 个合约")
    print(f"耗时: {elapsed}")
    print(f"{'='*80}\n")


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n用户中断分析")
    except Exception as e:
        print(f"\n❌ 错误: {str(e)}")
        import traceback
        traceback.print_exc()
