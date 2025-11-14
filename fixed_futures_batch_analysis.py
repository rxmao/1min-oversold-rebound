#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
期货合约批量超跌反弹分析系统 - 修正版
修复了原版本的未来函数问题，使用实时可执行的交易逻辑

主要改进：
1. 不再使用全局最小值作为入场点
2. 当超跌信号出现时立即入场
3. 统计所有超跌信号的反弹情况
4. 更真实的回测结果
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
# 数据路径
DATA_BASE_PATH = '/root/private_data/data/mrx/licai/data/future_1m_2000501_202509/全合约_1m_05-2506'

# 选择要分析的交易所
EXCHANGES = ['CFFEX', 'CZCE', 'DCE']
# EXCHANGES = ['CFFEX']  # 只分析中金所

# 筛选品种
SELECTED_VARIETIES = ['IM','JM']  # 只分析指定品种
# SELECTED_VARIETIES = []  # 分析所有品种

# 数据质量控制
MIN_BARS = 100  # 最少K线数量

# 超跌信号阈值
BIAS24_OVERSOLD = -1.0
BIAS60_OVERSOLD = -1.5
RSI_OVERSOLD = 30
KDJ_OVERSOLD = 20
WR_OVERSOLD = 80
VOLUME_SHRINK = 0.8
OVERSOLD_SCORE_THRESHOLD = 5  # 超跌得分阈值

# 信号确认参数（新增）
SIGNAL_CONFIRM_BARS = 2  # 信号确认K线数（避免瞬间信号）
MIN_SIGNAL_INTERVAL = 10  # 最小信号间隔（避免重复信号）

# 输出目录
OUTPUT_DIR = './futures_analysis_results_fixed'
OUTPUTS_DIR = './outputs/futures_analysis_fixed'

# ==================== 核心类 ====================

class FuturesOversoldAnalyzer:
    """期货超跌分析器 - 修正版"""
    
    def __init__(self, base_path):
        self.base_path = base_path
        self.results = []
        self.variety_summary = {}
        self.all_trades = []  # 存储所有交易信号
        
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
    
    def identify_oversold_signals(self, df):
        """识别超跌信号（实时可执行版本）"""
        try:
            conditions = pd.DataFrame(index=df.index)
            
            # 各项超跌条件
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
            
            # 计算超跌得分
            df['oversold_score'] = conditions.sum(axis=1)
            
            # 识别交易信号（实时逻辑）
            df['signal'] = False
            df['signal_confirmed'] = False
            
            # 当超跌得分达到阈值时产生信号
            df['signal'] = df['oversold_score'] >= OVERSOLD_SCORE_THRESHOLD
            
            # 信号确认（连续N根K线都满足条件）
            if SIGNAL_CONFIRM_BARS > 1:
                signal_sum = df['signal'].rolling(window=SIGNAL_CONFIRM_BARS).sum()
                df['signal_confirmed'] = signal_sum >= SIGNAL_CONFIRM_BARS
            else:
                df['signal_confirmed'] = df['signal']
            
            # 避免重复信号（间隔限制）
            df['final_signal'] = False
            last_signal_idx = -MIN_SIGNAL_INTERVAL - 1
            
            for idx in range(len(df)):
                if df.loc[idx, 'signal_confirmed'] and (idx - last_signal_idx > MIN_SIGNAL_INTERVAL):
                    df.loc[idx, 'final_signal'] = True
                    last_signal_idx = idx
            
            return df
            
        except Exception as e:
            print(f"    ✗ 信号识别错误: {str(e)}")
            return None
    
    def calculate_signal_rebounds(self, df):
        """计算每个信号的反弹情况"""
        trades = []
        
        signal_indices = df[df['final_signal'] == True].index.tolist()
        
        for signal_idx in signal_indices:
            entry_price = df.loc[signal_idx, 'close']
            entry_time = df.loc[signal_idx, 'datetime'] if 'datetime' in df.columns else signal_idx
            
            # 计算各时间段的反弹
            rebounds = {}
            for minutes in [5, 10, 15, 30, 60]:
                future_idx = signal_idx + minutes
                if future_idx < len(df):
                    exit_price = df.loc[future_idx, 'close']
                    rebound_pct = (exit_price / entry_price - 1) * 100
                    rebounds[f'rebound_{minutes}min'] = rebound_pct
                else:
                    rebounds[f'rebound_{minutes}min'] = None
            
            # 计算最大反弹（60分钟内）
            max_rebound = None
            max_rebound_time = None
            for i in range(1, min(61, len(df) - signal_idx)):
                future_idx = signal_idx + i
                price = df.loc[future_idx, 'close']
                rebound = (price / entry_price - 1) * 100
                if max_rebound is None or rebound > max_rebound:
                    max_rebound = rebound
                    max_rebound_time = i
            
            trade = {
                'signal_index': signal_idx,
                'entry_time': entry_time,
                'entry_price': entry_price,
                'oversold_score': df.loc[signal_idx, 'oversold_score'],
                'bias24': df.loc[signal_idx, 'BIAS24'],
                'bias60': df.loc[signal_idx, 'BIAS60'],
                'rsi14': df.loc[signal_idx, 'RSI14'],
                'k_value': df.loc[signal_idx, 'K'],
                **rebounds,
                'max_rebound_pct': max_rebound,
                'max_rebound_time': max_rebound_time
            }
            
            trades.append(trade)
        
        return trades
    
    def analyze_contract(self, file_path):
        """分析单个合约"""
        try:
            df = pd.read_csv(file_path)
            
            if len(df) < MIN_BARS:
                return None
            
            # 计算指标
            df = self.calculate_indicators(df)
            if df is None:
                return None
            
            # 识别信号
            df = self.identify_oversold_signals(df)
            if df is None:
                return None
            
            # 计算每个信号的反弹
            trades = self.calculate_signal_rebounds(df)
            
            # 保存所有交易
            for trade in trades:
                trade['contract'] = os.path.basename(file_path).replace('.csv', '')
                self.all_trades.append(trade)
            
            # 统计结果
            total_signals = len(trades)
            
            if total_signals > 0:
                trades_df = pd.DataFrame(trades)
                avg_rebound_5min = trades_df['rebound_5min'].dropna().mean()
                avg_rebound_10min = trades_df['rebound_10min'].dropna().mean()
                avg_rebound_30min = trades_df['rebound_30min'].dropna().mean()
                max_rebound_avg = trades_df['max_rebound_pct'].dropna().mean()
                win_rate_5min = len(trades_df[trades_df['rebound_5min'] > 0]) / len(trades_df['rebound_5min'].dropna()) * 100 if len(trades_df['rebound_5min'].dropna()) > 0 else 0
                win_rate_10min = len(trades_df[trades_df['rebound_10min'] > 0]) / len(trades_df['rebound_10min'].dropna()) * 100 if len(trades_df['rebound_10min'].dropna()) > 0 else 0
            else:
                avg_rebound_5min = None
                avg_rebound_10min = None
                avg_rebound_30min = None
                max_rebound_avg = None
                win_rate_5min = 0
                win_rate_10min = 0
            
            result = {
                'file_path': file_path,
                'contract': os.path.basename(file_path).replace('.csv', ''),
                'total_bars': len(df),
                'date_start': df['datetime'].min() if 'datetime' in df.columns else None,
                'date_end': df['datetime'].max() if 'datetime' in df.columns else None,
                'price_min': df['low'].min(),
                'price_max': df['high'].max(),
                'price_range_pct': (df['high'].max() - df['low'].min()) / df['low'].min() * 100,
                'total_signals': total_signals,
                'signals_per_1000_bars': total_signals / len(df) * 1000,
                'avg_rebound_5min': avg_rebound_5min,
                'avg_rebound_10min': avg_rebound_10min,
                'avg_rebound_30min': avg_rebound_30min,
                'max_rebound_avg': max_rebound_avg,
                'win_rate_5min': win_rate_5min,
                'win_rate_10min': win_rate_10min,
                'bias24_min': df['BIAS24'].min(),
                'rsi14_min': df['RSI14'].min(),
            }
            
            return result
            
        except Exception as e:
            print(f"    ✗ 分析错误 {file_path}: {str(e)}")
            return None
    
    def scan_and_analyze(self):
        """扫描并分析所有合约"""
        print("="*80)
        print("期货合约批量超跌反弹分析系统 - 修正版")
        print("="*80)
        print(f"\n数据路径: {self.base_path}")
        print(f"分析交易所: {', '.join(EXCHANGES)}")
        if SELECTED_VARIETIES:
            print(f"筛选品种: {', '.join(SELECTED_VARIETIES)}")
        print(f"\n重要改进: 使用实时可执行的交易信号，不再使用未来函数")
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
        
        # 计算品种级别的交易统计
        variety_trades = [t for t in self.all_trades 
                         if t['contract'].startswith(variety)]
        
        if variety_trades:
            trades_df = pd.DataFrame(variety_trades)
            overall_win_rate_5min = len(trades_df[trades_df['rebound_5min'] > 0]) / len(trades_df['rebound_5min'].dropna()) * 100 if len(trades_df['rebound_5min'].dropna()) > 0 else 0
            overall_win_rate_10min = len(trades_df[trades_df['rebound_10min'] > 0]) / len(trades_df['rebound_10min'].dropna()) * 100 if len(trades_df['rebound_10min'].dropna()) > 0 else 0
        else:
            overall_win_rate_5min = 0
            overall_win_rate_10min = 0
        
        summary = {
            'exchange': exchange,
            'variety': variety,
            'total_contracts': len(variety_results),
            'total_bars': df_variety['total_bars'].sum(),
            'avg_bars_per_contract': df_variety['total_bars'].mean(),
            'total_signals': df_variety['total_signals'].sum(),
            'signals_per_10000_bars': df_variety['total_signals'].sum() / df_variety['total_bars'].sum() * 10000,
            'avg_rebound_5min': df_variety['avg_rebound_5min'].dropna().mean(),
            'avg_rebound_10min': df_variety['avg_rebound_10min'].dropna().mean(),
            'avg_rebound_30min': df_variety['avg_rebound_30min'].dropna().mean(),
            'max_rebound_avg': df_variety['max_rebound_avg'].dropna().mean(),
            'overall_win_rate_5min': overall_win_rate_5min,
            'overall_win_rate_10min': overall_win_rate_10min,
            'min_bias24': df_variety['bias24_min'].min(),
            'min_rsi14': df_variety['rsi14_min'].min(),
            'avg_price_range_pct': df_variety['price_range_pct'].mean(),
            'max_price_range_pct': df_variety['price_range_pct'].max(),
        }
        
        self.variety_summary[f"{exchange}_{variety}"] = summary
        
        print(f"    ✓ 汇总: {len(variety_results)}个合约, "
              f"{summary['total_signals']}个交易信号, "
              f"5分钟胜率{overall_win_rate_5min:.1f}%")
    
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
        
        # 3. 所有交易记录
        if self.all_trades:
            trades_df = pd.DataFrame(self.all_trades)
            trades_file = os.path.join(output_dir, 'all_trades.csv')
            trades_df.to_csv(trades_file, index=False, encoding='utf-8-sig')
            print(f"✓ 所有交易记录: {trades_file} ({len(self.all_trades)}条)")
            
            # 生成交易统计报告
            self.generate_trade_statistics(trades_df, output_dir)
        
        # 4. 排名报告
        if self.results:
            self.generate_rankings(results_df, output_dir)
        
        # 5. 品种对比
        if self.variety_summary:
            self.generate_variety_comparison(variety_df, output_dir)
        
        # 6. 对比报告（与原版本）
        self.generate_comparison_report(output_dir)
        
        return output_dir
    
    def generate_trade_statistics(self, trades_df, output_dir):
        """生成交易统计报告"""
        stats_file = os.path.join(output_dir, 'trade_statistics.txt')
        
        with open(stats_file, 'w', encoding='utf-8') as f:
            f.write("="*80 + "\n")
            f.write("交易信号统计分析\n")
            f.write("="*80 + "\n\n")
            
            f.write(f"总交易信号数: {len(trades_df)}\n\n")
            
            f.write("反弹统计:\n")
            f.write("-"*40 + "\n")
            
            for period in [5, 10, 15, 30, 60]:
                col = f'rebound_{period}min'
                if col in trades_df.columns:
                    valid_data = trades_df[col].dropna()
                    if len(valid_data) > 0:
                        f.write(f"\n{period}分钟反弹:\n")
                        f.write(f"  平均值: {valid_data.mean():.3f}%\n")
                        f.write(f"  中位数: {valid_data.median():.3f}%\n")
                        f.write(f"  最大值: {valid_data.max():.3f}%\n")
                        f.write(f"  最小值: {valid_data.min():.3f}%\n")
                        f.write(f"  胜率: {len(valid_data[valid_data > 0]) / len(valid_data) * 100:.1f}%\n")
            
            f.write("\n" + "="*80 + "\n")
            f.write("超跌指标分布:\n")
            f.write("-"*40 + "\n")
            f.write(f"平均BIAS24: {trades_df['bias24'].mean():.3f}%\n")
            f.write(f"平均RSI14: {trades_df['rsi14'].mean():.2f}\n")
            f.write(f"平均超跌得分: {trades_df['oversold_score'].mean():.2f}\n")
        
        print(f"✓ 交易统计: {stats_file}")
    
    def generate_rankings(self, results_df, output_dir):
        """生成排名报告"""
        # 信号最多的合约
        top_signals = results_df.nlargest(20, 'total_signals')[
            ['exchange', 'variety', 'contract', 'total_signals', 
             'avg_rebound_5min', 'avg_rebound_10min', 'win_rate_5min']
        ]
        ranking_file = os.path.join(output_dir, 'top_signal_contracts.csv')
        top_signals.to_csv(ranking_file, index=False, encoding='utf-8-sig')
        print(f"✓ 信号排名: {ranking_file}")
        
        # 反弹最强的合约
        valid_rebound = results_df.dropna(subset=['avg_rebound_5min'])
        if len(valid_rebound) > 0:
            top_rebound = valid_rebound.nlargest(20, 'avg_rebound_5min')[
                ['exchange', 'variety', 'contract', 'total_signals',
                 'avg_rebound_5min', 'avg_rebound_10min', 'win_rate_5min']
            ]
            rebound_file = os.path.join(output_dir, 'top_rebound_contracts.csv')
            top_rebound.to_csv(rebound_file, index=False, encoding='utf-8-sig')
            print(f"✓ 反弹排名: {rebound_file}")
    
    def generate_variety_comparison(self, variety_df, output_dir):
        """生成品种对比报告"""
        exchanges = variety_df['exchange'].unique()
        
        for exchange in exchanges:
            exchange_data = variety_df[variety_df['exchange'] == exchange].copy()
            exchange_data = exchange_data.sort_values('total_signals', ascending=False)
            
            exchange_file = os.path.join(output_dir, f'{exchange}_varieties_comparison.csv')
            exchange_data.to_csv(exchange_file, index=False, encoding='utf-8-sig')
            print(f"✓ {exchange}品种对比: {exchange_file}")
    
    def generate_comparison_report(self, output_dir):
        """生成与原版本的对比报告"""
        report_file = os.path.join(output_dir, 'version_comparison.txt')
        
        with open(report_file, 'w', encoding='utf-8') as f:
            f.write("="*80 + "\n")
            f.write("修正版 vs 原版本 对比说明\n")
            f.write("="*80 + "\n\n")
            
            f.write("【原版本问题】\n")
            f.write("-"*40 + "\n")
            f.write("1. 使用BIAS24全局最小值作为入场点\n")
            f.write("2. 存在未来函数，实盘无法执行\n")
            f.write("3. 回测结果过于乐观\n")
            f.write("4. 只计算一个最优点的反弹\n\n")
            
            f.write("【修正版改进】\n")
            f.write("-"*40 + "\n")
            f.write("1. 超跌信号出现时立即入场\n")
            f.write("2. 完全基于实时数据，可实盘执行\n")
            f.write("3. 统计所有信号的平均表现\n")
            f.write("4. 增加信号确认和间隔控制\n")
            f.write("5. 提供详细的交易记录\n\n")
            
            f.write("【预期差异】\n")
            f.write("-"*40 + "\n")
            f.write("- 信号数量增加（不只是最低点）\n")
            f.write("- 平均反弹幅度降低（包含次优入场点）\n")
            f.write("- 胜率更真实（有赢有输）\n")
            f.write("- 结果更保守但更可信\n\n")
            
            f.write("【使用建议】\n")
            f.write("-"*40 + "\n")
            f.write("1. 使用修正版进行策略评估\n")
            f.write("2. 关注胜率和平均反弹\n")
            f.write("3. 考虑加入止损机制\n")
            f.write("4. 实盘前进行小仓位测试\n")
        
        print(f"✓ 版本对比: {report_file}")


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
    print(f"修正版分析完成！")
    print(f"所有结果已保存至: {output_dir}")
    print(f"共分析 {len(analyzer.results)} 个合约")
    print(f"共识别 {len(analyzer.all_trades)} 个交易信号")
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