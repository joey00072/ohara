gate() {  # -> 0 pass, 1 fail; echoes the numbers
  local losses load
  losses=$(grep -o '"loss": [-0-9.eEnaif]*' $R/metrics.jsonl | awk '{print $2}' | head -30)
  load=$(grep -o '"moe_max_load": [0-9.]*' $R/metrics.jsonl | awk '{print $2}' | sed -n '11,30p' | sort -g \
         | awk '{a[NR]=$1} END {print (NR%2 ? a[(NR+1)/2] : (a[NR/2]+a[NR/2+1])/2)}')
  echo "step-1 loss $(echo "$losses" | head -1), max loss steps 1-30 $(echo "$losses" | sort -g | tail -1), median moe_max_load steps 11-30 $load"
  echo "$losses" | awk '$1 != $1+0 || $1 > 2.0 {bad=1} END {exit bad}' || return 1
  awk -v l="$load" -v m="$LOAD_MAX" 'BEGIN {exit !(l <= m)}'
}
