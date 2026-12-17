#!/bin/bash
# apraxia_app_dev.command
# v1.3以降・開発用アプリの起動スクリプト（macOS専用）
#
# 研究用（v1.2）の apraxia_app.command とは完全に独立しており、
# このフォルダ（~/Developer/apraxia-analysis-v1.3-dev/）内の
# .venv・models・results・設定ファイルのみを使用する。
# 研究用フォルダ（~/Desktop/My Project/apraxia-analysis-main/）には
# 一切アクセスしない。

cd "$(dirname "$0")"

if [ ! -f ".venv/bin/python" ]; then
    echo "========================================"
    echo "エラー: 開発用 .venv が見つかりません"
    echo "  $(pwd)/.venv を確認してください。"
    echo "========================================"
    read -p "Enterキーで終了..."
    exit 1
fi

echo "=================================================="
echo " Apraxia Analysis [開発用 / develop ブランチ]"
echo " フォルダ: $(pwd)"
echo "=================================================="
echo "研究用アプリ（apraxia_analysis.app）とは別の環境です。"
echo

export TK_SILENCE_DEPRECATION=1
".venv/bin/python" apraxia_app.py
