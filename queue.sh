#!/bin/bash
# bash queue.shで実行できる
# スクリプトファイルのあるディレクトリに移動
cd `dirname $0`
source ../.venv/bin/activate

# ディレクトリ(pyerror, pyqueue)がなければ作成
mkdir -p pyerror
mkdir -p pyqueue

# 少し待つ
echo "waiting...put your python file in py_queue folder."
sleep 1

# 無限ループでファイルを実行し続ける
while true; do
    # フォルダ内のPythonファイルのリストを取得
    files=$(find "$(pwd)/pyqueue/" -maxdepth 1 -type f -name "*.py" | sort)

    # ファイルがなければ少し待機
    if [[ -z $files ]]; then
        sleep 10
    fi

    # 各Pythonファイルに対して
    for file in $files; do
        echo "Executing $file..."
        # Pythonファイルをpwdに移動して実行
        # このときPythonファイルが'_tmp.py'になっていなければ'.py'から'_tmp.py'に変更する
        filenametmp=$(basename $file | sed -e 's/.py/_tmp.py/')
        filetmp=$(pwd)/$filenametmp
        mv "$file" "$filetmp"
        python "$filetmp"

        # 実行が正常に終了しない場合はpyerrorフォルダに移動
        if [ $? -eq 0 ]; then
            rm "$filetmp"
            echo "Executed and removed $filetmp."
        else
            mv "$filetmp" "$(pwd)/pyerror/$(basename $file)"
            echo "Failed to execute $filetmp"
        fi

        # 少し待つ
        echo "waiting...put your python file in py_queue folder."
        sleep 1

        break
    done
done