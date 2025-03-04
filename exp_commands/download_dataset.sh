#!/bin/bash

echo Downloading Dataset

mkdir dataset_name
cd dataset_name

echo Store the PIDs to catch errors

pids=""
RESULT=0

echo Download Each Part of the Dataset - start

for i in $(seq 0 9); do
    wget https://data.vision.ee.ethz.ch/cvl/rrothe/imdb-wiki/static/imdb_$i.tar &
    pids="$pids $!"
done

echo "This can take about 1 hr"

for pid in $pids; do
    wait $pid || let "RESULT=1"
done

echo Download Each Part of the Dataset - end

echo Store the PIDs to catch errors

pids=""
RESULT=0

echo Extract Zip files for Εach Part of the Dataset - start

for i in $(seq 0 9); do
    tar xvf imdb_$i.tar && rm -rf imdb_$i.tar &
    pids="$pids $!"

done

for pid in $pids; do
    wait $pid || let "RESULT=1"
done

echo Extract Zip files for Εach Part of the Dataset - end

cd ..