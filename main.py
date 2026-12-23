import random
import numpy as np
import cupy as cp
from time import perf_counter_ns
def fill_unique_dummy(size):
    return [f"dummy_{i}" for i in range(size)]

def np_matmult(arr, arr1):
    list_a = np.array(arr)
    list_b = np.array(arr1)
    return np.matmul(list_a, list_b)


def cuda_matmult(arr, arr1):
    gpu = cp.cuda.Device.from_pci_bus_id("0000:01:00.0")
    list_a = cp.array(arr)
    list_b = cp.array(arr1)
    return cp.matmul(list_a, list_b)

def matrixmult(arr, arr1):
    dim0 = len(arr)
    dim1 = len(arr[0])
    dim3 = len(arr1[0])

    result = [[0 for _ in range(dim3)] for _ in range(dim0)]

    for i in range(dim0):
        for k in range(dim1):
            for j in range(dim3):
                result[i][j] += arr[i][k] * arr1[k][j]

    return result

def main():
    inout = input("Enter a matrix size: ").split()
    dim0 = int(inout[0])
    dim1 = int(inout[1])
    inout1 = input("Enter a matrix size: ").split()
    dim2 = int(inout1[0])
    dim3 = int(inout1[1])

    if(dim1 != dim2):
        return -1 # invalid dim for mult 


    arr1 = []
    for i in range(dim0):           
        row = []                    
        for j in range(dim1):       
            row.append(random.randint(0, 10))
        arr1.append(row)           


    arr2 = []
    for i in range(dim2):
        row = []
        for j in range(dim3):
            row.append(random.randint(0, 10))
        arr2.append(row)

    start = perf_counter_ns()
    res = matrixmult(arr1, arr2)
    elapsed_ns = perf_counter_ns() - start
    print(f"Matrix multiplication took {elapsed_ns / 1_000_000:.3f} ms")

    #same for np version
    start = perf_counter_ns()
    res = np_matmult(arr1, arr2)
    elapsed_ns = perf_counter_ns() - start
    print(f"Matrix multiplication numpy took {elapsed_ns / 1_000_000:.3f} ms")

    #same for cudapy version
    start = perf_counter_ns()
    res = cuda_matmult(arr1, arr2)
    elapsed_ns = perf_counter_ns() - start
    print(f"Matrix multiplication cudapy took {elapsed_ns / 1_000_000:.3f} ms")
    
   # print("Result Matrix is:")
   # for row in res:
    #    print(row)
if __name__ == "__main__":
    main()
