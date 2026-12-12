#!/bin/bash
# usage: run_capped.sh <client.js>  -- 20 s wall clock, 2M VM steps
SVM_DEBUG_MAX=2000000 perl -e 'alarm 20; exec @ARGV' node "$1" 2>&1
