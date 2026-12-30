#!/bin/sh
n=$(wc -l < /app/data.txt | tr -d ' ')
echo "$n" > /app/count.txt
printf '{"file": "/app/data.txt", "lines": %s}\n' "$n" > /app/summary.json
