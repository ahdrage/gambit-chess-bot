#!/bin/bash
# Start a long command on the VM in the background and free the single ssh slot.
# colab ssh stays attached while any child holds the channel, so we kill the local ssh after launch;
# the remote job (setsid nohup) survives. Usage: bash scripts/vm_bg.sh <session> <logname> <command...>
S=$1; L=$2; shift 2
colab ssh -s "$S" -- "cd /content && setsid nohup bash -c '$*' > joblogs/$L.log 2>&1 < /dev/null &" </dev/null >/dev/null 2>&1 &
sleep 20
pkill -f "colab_cli.cli ssh --proxy-mode -s $S" 2>/dev/null
pkill -f "ssh -o ProxyCommand=.*-s $S " 2>/dev/null
sleep 10
echo "launched $L"
