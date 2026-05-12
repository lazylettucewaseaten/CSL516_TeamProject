#!/bin/bash

# Fixed args
EPOCHS=50
CMP_TYPE="cmpx"
NODE_CMP=1
BASELINE=1

# Loop over datasets with their params
declare -A K_MAP
declare -A T_MAP
declare -A N_MAP

K_MAP=( 
  [COLLAB]=1 [DD]=2 [PTC]=3 [PROTEINS]=2 
  [IMDBBINARY]=1 [IMDBMULTI]=3 [NCI1]=1 [NCI109]=1 
)

T_MAP=( 
  [COLLAB]=2 [DD]=2 [PTC]=4 [PROTEINS]=1 
  [IMDBBINARY]=2 [IMDBMULTI]=1 [NCI1]=2 [NCI109]=1 
)

N_MAP=( 
  [COLLAB]=16 [DD]=16 [PTC]=16 [PROTEINS]=4 
  [IMDBBINARY]=16 [IMDBMULTI]=4 [NCI1]=16 [NCI109]=8 
)

# Run experiments
for DATASET in    PTC IMDBMULTI NCI1 NCI109
do
  echo "Running $DATASET ..."

  python3 main.py \
    --dataset $DATASET \
    --node_cmp $NODE_CMP \
    --edge_info $NODE_CMP \
    --cmp_type $CMP_TYPE \
    --K ${K_MAP[$DATASET]} \
    --T ${T_MAP[$DATASET]} \
    --s ${N_MAP[$DATASET]} \
    --epochs 3
    #--baseline $BASELINE\

  echo "Finished $DATASET"
  echo "-----------------------------------"
done
