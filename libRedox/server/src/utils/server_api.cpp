#include "../../include/utils/server_api.h"

/**
 * Sets up the Server of Redox.
 *
 * @param dataset_path The path to the origin dataset to be used for training.
 * @param chunk_size The size of data chunks to be processed (files/chunk).
 * @param batch_size The number of samples in each training batch.
 * @param cache_ratio The ratio of data to be cached in memory.
 * @param nodes_num The number of training nodes.
 * @param worker_num The number of workers per training node.
 * @param gpu_num The number of GPU devices per training node.
 * @param rank The rank of the current node in the distributed setup.
 * @param seed The seed for random sampling.
 * @param train Flag indicating whether this server is set up for the training phase (1) or validation (0).
 */

void Setup(wchar_t *dataset_path, int chunk_size, int batch_size, float cache_ratio,
           int nodes_num, int worker_num, int gpu_num, int rank, int seed, int train)
{
    std::cout << "***Server of Redox Setup begin" << std::endl;
    using type = std::codecvt_utf8<wchar_t>;
    std::wstring_convert<type, wchar_t> converter;
    std::string str_dataset_path = converter.to_bytes(dataset_path);

    std::cout << "***Server of CConfiguration Setup begin" << std::endl;
    CConfiguration *configuration = InitConfigration();

    std::cout << "***Server of CDataManager Setup begin" << std::endl;
    data_manager = new CDataManager(str_dataset_path, chunk_size, batch_size, cache_ratio, nodes_num, rank, worker_num, configuration);

    std::cout << "***Server of CSampler Setup begin" << std::endl;
    sampler = new CSampler(data_manager, nodes_num, rank, worker_num, gpu_num, batch_size, seed);

    std::cout << "***Server of data_manager->set_sampler Setup begin" << std::endl;
    data_manager->set_sampler(sampler);

    std::cout << "***Server of CCommunicatorBackend Setup begin" << std::endl;
    communicator_backend = new CCommunicatorBackend(data_manager, sampler, rank, nodes_num, worker_num, configuration);
    data_manager->set_communicator_backend(communicator_backend);

    std::cout << "***Server of InitCSPort Setup begin" << std::endl;
    InitCSPort(worker_num, train);
    std::cout << "***Server of Redox Setup success" << std::endl;
}

CConfiguration *InitConfigration()
{
    char buff[1000];
    getcwd(buff, 1000);
    std::string currentDirectory = buff;
    std::string configure_path = currentDirectory + "/libRedox/configure/grpc_configure.cfg";
    return new CConfiguration(configure_path);
}

/**
 * Initializes the interface for communication with various Clients on this node.
 */

void InitCSPort(int worker_num, int train)
{
    for (int worker_id = 0; worker_id < worker_num; ++worker_id)
    {
        CClientServerPort *cs_port = new CClientServerPort(worker_id, data_manager, train);
        v_cs_port.push_back(cs_port);
    }
}

/**
 * Set up a new epoch.
 *
 * Two synchronizations are required upon setting up a new epoch.
 * The first synchronization ensures that all nodes are ready to enter the new epoch.
 * The second synchronization ensures that all nodes have completed setting up the new epoch in the Server of Redox.
 */
void SetEpoch(int epoch)
{
    communicator_backend->nodes_synch(0);
    data_manager->new_epoch();
    sampler->set_epoch(epoch);
    communicator_backend->nodes_synch(1);
}