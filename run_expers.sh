#!/bin/bash

## Usage
## bash run_expers.sh > commands
## cat commands | xargs -n1 -P8 -I{} /bin/sh -c "{}" 

# some buffer for GPU scheduling at the start
echo sleep 20
echo sleep 40
echo sleep 60
echo sleep 80
echo sleep 100
echo sleep 120
echo sleep 140

for i in 1, 2, 3, 4, 5
do

    # for probType in simple
    # do

    #     # echo python method.py --probType $probType --useCompl True --epochs 1000
    #     # echo python ALM_without_grad.py --probType $probType --softWeight 2 --alpha 10 --kEpochs 5
    #     # echo python ALM_with_grad.py --probType $probType --softWeight 2 --alpha 10 --kEpochs 5
    #     # echo python ALM_with_cvx.py --probType $probType --softWeight 10 --alpha 10 --kEpochs 5
    #     # echo python ALM_w_grad_cvx.py --probType $probType --softWeight 50 --alpha 10 --kEpochs 5
    #     # echo python baseline_opt.py --probType $probType

    #     for numIneq in 10 30 70 90
    #     do
    #         # echo python method.py --probType $probType --simpleIneq $numIneq --useCompl True --epochs 1000
    #         echo python ALM_without_grad.py --probType $probType --simpleIneq $numIneq --softWeight 2 --alpha 10 --kEpochs 5
    #         echo python ALM_with_grad.py --probType $probType --simpleIneq $numIneq --softWeight 2 --alpha 10 --kEpochs 5
    #         echo python ALM_with_cvx.py --probType $probType --simpleIneq $numIneq --softWeight 10 --alpha 10 --kEpochs 5
    #         echo python ALM_w_grad_cvx.py --probType $probType --simpleIneq $numIneq --softWeight 50 --alpha 10 --kEpochs 5
    #         echo python baseline_opt.py --probType $probType --simpleIneq $numIneq
    #     done

    #     for numEq in 10 30 70 90
    #     do
    #         # echo python method.py --probType $probType --simpleEq $numEq --useCompl True --epochs 1000
    #         echo python ALM_without_grad.py --probType $probType --simpleEq $numEq --softWeight 2 --alpha 10 --kEpochs 5
    #         echo python ALM_with_grad.py --probType $probType --simpleEq $numEq --softWeight 2 --alpha 10 --kEpochs 5
    #         echo python ALM_with_cvx.py --probType $probType --simpleEq $numEq --softWeight 10 --alpha 10 --kEpochs 5
    #         echo python ALM_w_grad_cvx.py --probType $probType --simpleEq $numEq --softWeight 50 --alpha 10 --kEpochs 5
    #         echo python baseline_opt.py --probType $probType --simpleEq $numEq
    #     done

    # done

#     for probType in nonconvex
#     do
#         # echo python method.py --probType $probType --useCompl True --epochs 1000
#         # echo python ALM_without_grad.py --probType $probType --softWeight 2 --alpha 10 --kEpochs 5
#         # echo python ALM_with_grad.py --probType $probType --softWeight 2 --alpha 10 --kEpochs 5
#         # echo python ALM_with_cvx.py --probType $probType --softWeight 10 --alpha 10 --kEpochs 5
#         # echo python ALM_w_grad_cvx.py --probType $probType --softWeight 50 --alpha 10 --kEpochs 5
# #        echo python baseline_opt.py --probType $probType
#         for numIneq in 10 30 70 90
#         do
#             echo python method.py --probType $probType --nonconvexIneq $numIneq --useCompl True --epochs 1000
#             # echo python ALM_without_grad.py --probType $probType --nonconvexIneq $numIneq --softWeight 2 --alpha 10 --kEpochs 5
#             # echo python ALM_with_grad.py --probType $probType --nonconvexIneq $numIneq --softWeight 2 --alpha 10 --kEpochs 5
#             # echo python ALM_with_cvx.py --probType $probType --nonconvexIneq $numIneq --softWeight 10 --alpha 10 --kEpochs 5
#             # echo python ALM_w_grad_cvx.py --probType $probType --nonconvexIneq $numIneq --softWeight 50 --alpha 10 --kEpochs 5
#             # echo python baseline_opt.py --probType $probType --nonconvexIneq $numIneq
#         done

#         # for numEq in 10 30 70 90
#         # do
#         #     # echo python method.py --probType $probType --nonconvexEq $numEq --useCompl True --epochs 1000
#         #     echo python ALM_without_grad.py --probType $probType --nonconvexEq $numEq --softWeight 2 --alpha 10 --kEpochs 5
#         #     echo python ALM_with_grad.py --probType $probType --nonconvexEq $numEq --softWeight 2 --alpha 10 --kEpochs 5
#         #     echo python ALM_with_cvx.py --probType $probType --nonconvexEq $numEq --softWeight 10 --alpha 10 --kEpochs 5
#         #     echo python ALM_w_grad_cvx.py --probType $probType --nonconvexEq $numEq --softWeight 50 --alpha 10 --kEpochs 5
#         #     # echo python baseline_opt.py --probType $probType --nonconvexEq $numEq
#         # done
#     done

    # for probType in acopf57
    # do
    #     echo python method.py --probType $probType --useCompl True --epochs 1000 --kEpochs 5
    #     echo python ALM_without_grad.py --probType $probType --softWeight 1 --alpha 2 --kEpochs 5
    #     echo python ALM_with_grad.py --probType $probType --softWeight 1 --alpha 2 --kEpochs 5
    #     echo python ALM_with_cvx.py --probType $probType --softWeight 1 --alpha 2 --kEpochs 5
    #     echo python ALM_w_grad_cvx.py --probType $probType --softWeight 1 --alpha 2 --kEpochs 5
    #     echo python baseline_opt.py --probType $probType
    # done

#    for probType in acopf118
#    do
#        echo python ALM_without_grad.py --probType $probType --softWeight 0.1 --alpha 2 --kEpochs 5
#        echo python ALM_with_grad.py --probType $probType --softWeight 0.1 --alpha 2 --kEpochs 5
#        echo python ALM_with_cvx.py --probType $probType --softWeight 0.01 --alpha 12 --kEpochs 5
#        echo python ALM_w_grad_cvx.py --probType $probType --softWeight 0.01 --alpha 12 --kEpochs 5
#        echo python baseline_opt.py --probType $probType
#    done

done
