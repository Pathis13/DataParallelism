import matplotlib.pyplot as plt
import csv
from collections import defaultdict


with open('data.csv', mode='r') as file:
    csv_reader = csv.DictReader(file)
    data_list = list(csv_reader)


def time_plot(device_type):

    loading_times = defaultdict(list)
    compute_times = defaultdict(list)
    total_times = defaultdict(list)

    batch_size = 32

    for data in data_list:
        if data['device_type'] == device_type and data['batch_size'] == str(batch_size):
            n = int(data['num_devices'])
            loading_times[n].append(float(data['loading_time']))
            total_times[n].append(float(data['total_time']))
            compute_times[n].append(float(data['compute_time']))
                
    num_devices = sorted(loading_times.keys())

    avg_loading = [sum(loading_times[n]) / len(loading_times[n]) for n in num_devices]
    avg_compute = [sum(compute_times[n]) / len(compute_times[n]) for n in num_devices]
    avg_total = [sum(total_times[n]) / len(total_times[n]) for n in num_devices]

    plt.plot(num_devices, avg_total, 'o-b', label='Total time')
    plt.plot(num_devices, avg_compute, 'o-g', label='Compute time')
    plt.plot(num_devices, avg_loading, 'o-r', label='Loading time')

    plt.title(f"{device_type} time comparaison (batch size {batch_size})")
    plt.xlabel(f"number of {device_type}")
    plt.ylabel("time (s)")

    plt.legend()

    plt.show()


def throughput_plot(device_type, batch_size = None):
    """batch size for gpu: 16, 32, 64, 128  
    batch size for cpu: 32"""

    total_times = defaultdict(list)
    throughput = defaultdict(list)

    if device_type == 'cpu':
        batch_size = 32

    for data in data_list:
        if data['device_type'] == device_type and data['batch_size'] == str(batch_size):
            n = int(data['num_devices'])
            total_times[n].append(float(data['total_time']))
                
    num_devices = sorted(total_times.keys())

    avg_total = [sum(total_times[n]) / len(total_times[n]) for n in num_devices]
    throughput = [batch_size / avg_total[n-1] for n in num_devices]

    plt.plot(num_devices, throughput, 'o-b', label='Throughput')

    plt.title(f"{device_type} throughput (batch size {batch_size})")
    plt.xlabel(f"number of {device_type}")
    plt.ylabel("throughput (images/s)")

    plt.legend()

    plt.show()


def optimal_number_gpus():
    
    optimal_gpus = []
    batch_sizes = [16, 32, 64, 128]

    for batch_size in batch_sizes:
        total_times = defaultdict(list)

        for data in data_list:
            if data['device_type'] == 'gpu' and data['batch_size'] == str(batch_size):
                n = int(data['num_devices'])
                total_times[n].append(float(data['total_time']))
                    
        num_devices = sorted(total_times.keys())

        avg_total = [sum(total_times[n]) / len(total_times[n]) for n in num_devices]

        throughput = [batch_size / avg_total[n-1] for n in num_devices]

        avg_total = {n: sum(times) / len(times) for n, times in total_times.items()}
        throughput = {n: batch_size / avg_total[n] for n in num_devices}

        best_gpu = max(throughput, key=throughput.get)

        optimal_gpus.append(best_gpu)

    plt.plot(batch_sizes, optimal_gpus, 'o-b', label='Throughput')

    plt.title("number of gpus vs batch sizes")
    plt.xlabel("batch sizes")
    plt.ylabel("Optimal number of gpus")

    plt.legend()

    plt.show()


# time_plot('gpu')
# throughput_plot('gpu', 32)
optimal_number_gpus()