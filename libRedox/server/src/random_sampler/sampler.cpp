#include "../../include/random_sampler/sampler.h"

CSampler::CSampler(CDataManager *data_manager, int nodes_num, int rank, int worker_num, int gpu_num, int batch_size, int seed)
{
    this->m_data_manager = data_manager;
    this->m_nodes_num = nodes_num;
    this->m_rank = rank;
    this->m_worker_num = worker_num;
    this->m_gpu_num = gpu_num;
    this->m_batch_size = batch_size;
    this->m_seed = seed;

    this->m_mem_loc_num = this->m_data_manager->get_mem_loc_num();
    this->m_file_num = this->m_data_manager->get_file_num();
    this->m_chunk_group_num = this->m_data_manager->get_chunk_group_num();

    this->m_chunk_group_node_map = std::vector<int>(this->m_chunk_group_num);
    this->m_file_idxs = std::vector<int>(this->m_file_num);
    this->m_node_file_idxs_map = std::vector<std::vector<int>>(this->m_nodes_num);
    this->m_node_file_fetched_map = std::vector<std::vector<bool>>(this->m_nodes_num);
    this->m_node_chunk_group_map = std::vector<std::vector<int>>(this->m_nodes_num);
    this->m_node_mem_loc_num_map = vector<int>(this->m_nodes_num);
    this->m_node_start_mem_loc_map = vector<int>(this->m_nodes_num);
    this->m_node_mem_loc_last_request_idx_map = std::vector<std::vector<WorkerRequestIdx>>(this->m_nodes_num, std::vector<WorkerRequestIdx>(this->m_mem_loc_num));
    this->m_remote_requests_to_local_map = std::vector<std::vector<std::vector<int>>>(this->m_nodes_num, std::vector<std::vector<int>>(this->m_worker_num));
    this->m_remote_requests_to_local_idx_map = std::vector<std::vector<std::unordered_map<int, int>>>(this->m_nodes_num, std::vector<std::unordered_map<int, int>>(this->m_worker_num));
    this->m_node_worker_fetch_queue = std::vector<std::vector<std::priority_queue<int, std::vector<int>, std::greater<int>>>>(this->m_nodes_num,
                                                                                                                              std::vector<std::priority_queue<int, std::vector<int>, std::greater<int>>>(this->m_worker_num));
    this->m_node_worker_request_idx_loc_map =
        std::vector<std::vector<std::unordered_map<int, int>>>(
            this->m_nodes_num, 
            std::vector<std::unordered_map<int, int>>(
                this->m_worker_num 
                ));

    this->m_epoch = -1;
    this->AllocateNodeChunkGroups();
    this->set_epoch(0);
    this->InitMtxs();
    std::cout << "CSampler init success" << std::endl;
}

/**
 * The mutex for memory location here is distinct from the mutex in the memory backend.
 * It is used to prevent the inconsistency of data caused by multiple workers from the same node
 * simultaneously issuing requests to the same target node, thus preventing the same memory location
 * from being prefetched simultaneously.
 */

void CSampler::InitMtxs()
{
    this->m_mem_loc_mtx_map = std::vector<std::vector<std::mutex *>>(this->m_nodes_num);
    for (int node_id = 0; node_id < this->m_nodes_num; ++node_id)
    {
        for (int mem_loc = 0; mem_loc < this->m_mem_loc_num; ++mem_loc)
        {
            std::mutex *mtx = new std::mutex;
            this->m_mem_loc_mtx_map[node_id].push_back(mtx);
        }
    }
}

void CSampler::mem_loc_mtx_lock(int node_id, int request_idx)
{
    int mem_loc = this->get_mem_loc_by_request_idx(node_id, request_idx);
    this->m_mem_loc_mtx_map[node_id][mem_loc]->lock();
}

void CSampler::mem_loc_mtx_unlock(int node_id, int request_idx)
{
    int mem_loc = this->get_mem_loc_by_request_idx(node_id, request_idx);
    this->m_mem_loc_mtx_map[node_id][mem_loc]->unlock();
}

/**
 *  Allocate nodes for chunk group read permissions
 */
void CSampler::AllocateNodeChunkGroups()
{
    int chunk_group_num_per_node = static_cast<int>(std::ceil(static_cast<double>(this->m_chunk_group_num) / this->m_nodes_num));
    int node_id = 0;
    int node_allocated_chunk_group_num = 0;
    int mem_loc = 0;
    this->m_node_start_mem_loc_map[node_id] = mem_loc;
    for (int chunk_group_id = 0; chunk_group_id < this->m_chunk_group_num; ++chunk_group_id)
    {
        if (node_allocated_chunk_group_num == chunk_group_num_per_node)
        {
            node_id += 1;
            node_allocated_chunk_group_num = 0;
            this->m_node_mem_loc_num_map[node_id] = 0;
            this->m_node_start_mem_loc_map[node_id] = mem_loc;
        }
        this->m_node_mem_loc_num_map[node_id] += this->m_data_manager->get_chunk_group_mem_loc_num(chunk_group_id);
        mem_loc += this->m_data_manager->get_chunk_group_mem_loc_num(chunk_group_id);
        this->m_chunk_group_node_map[chunk_group_id] = node_id;
        this->m_node_chunk_group_map[node_id].push_back(chunk_group_id);
        node_allocated_chunk_group_num += 1;
    }
}

void CSampler::set_epoch(int epoch)
{
    if (epoch != this->m_epoch)
    {
        this->m_epoch = epoch;
        this->NewEpoch();
    }
}

void CSampler::NewEpoch()
{
    this->InitIndices();
    this->ShuffleIndices();
    this->AllocateNodeIndices();
    this->ResetRemoteRequestInfo();
}

void CSampler::InitIndices()
{
    for (int idx = 0; idx < this->m_file_num; ++idx)
    {
        this->m_file_idxs[idx] = idx;
    }
}

/**
 * Generate a random access sequence for each epoch based on a random seed.
 * */
void CSampler::ShuffleIndices()
{
    std::mt19937 rng(this->m_epoch + this->m_seed);
    std::shuffle(this->m_file_idxs.begin(), this->m_file_idxs.end(), rng);
}

/**
 * Allocate the generated random access sequences to nodes.
 */
void CSampler::AllocateNodeIndices()
{
    for (int node_id = 0; node_id < this->m_nodes_num; ++node_id)
    {
        for (int mem_loc = 0; mem_loc < static_cast<int>(this->m_node_mem_loc_last_request_idx_map[node_id].size()); ++mem_loc)
        {
            this->m_node_mem_loc_last_request_idx_map[node_id][mem_loc].worker_id = -1;
            this->m_node_mem_loc_last_request_idx_map[node_id][mem_loc].request_idx = -1;
        }
    }

    if (this->m_epoch == 0)
    {
        int node_id;
        for (int idx = 0; idx < this->m_file_num; ++idx)
        {
            node_id = idx % this->m_nodes_num;
            int file_idx = this->m_file_idxs[idx];
            this->m_node_file_idxs_map[node_id].push_back(file_idx);
            this->m_node_file_fetched_map[node_id].push_back(false);
        }
    }
    else
    {
        int node_id;
        int map_idx = 0;
        for (int idx = 0; idx < this->m_file_num; ++idx)
        {
            node_id = idx % this->m_nodes_num;
            int file_idx = this->m_file_idxs[idx];
            if (idx != 0 && node_id == 0)
            {
                ++map_idx;
            }
            this->m_node_file_idxs_map[node_id][map_idx] = file_idx;
            this->m_node_file_fetched_map[node_id][map_idx] = false;
        }
    }
}

/**
 ** Reset remote request to local node info before each epoch.
 * Calculate which chunks need to be fetched from the current node in the access sequence
 * of workers on other nodes, based on the allocation of chunk groups to nodes, facilitating
 * direct determination during prefetching.
 */
void CSampler::ResetRemoteRequestInfo()
{

    for (int node_id = 0; node_id < this->m_nodes_num; ++node_id)
    {
        for (int worker_id = 0; worker_id < this->m_worker_num; ++worker_id)
        {
            this->m_node_worker_request_idx_loc_map[node_id][worker_id].clear();
        }
    }

    int gpu_worker_num = this->m_worker_num / this->m_gpu_num;
    for (int node_id = 0; node_id < this->m_nodes_num; ++node_id)
    {
        int worker_id;
        std::vector<std::vector<int>> check_node_worker_idx = std::vector<std::vector<int>>(this->m_worker_num);
        int gpu_file_idxs_num = (static_cast<int>(this->m_node_file_idxs_map[node_id].size()) + this->m_gpu_num - 1) / this->m_gpu_num;
        for (int request_idx = 0; request_idx < static_cast<int>(this->m_node_file_idxs_map[node_id].size()); ++request_idx)
        {
            int file_idx = this->m_node_file_idxs_map[node_id][request_idx];
            int chunk_group_id = this->m_data_manager->get_file_chunk_group_id(file_idx);

            int gpu_id = request_idx / gpu_file_idxs_num;
            int base_request_idx = gpu_file_idxs_num * gpu_id;
            int base_worker_id = gpu_worker_num * gpu_id;

            worker_id = ((request_idx - base_request_idx) / this->m_batch_size) % gpu_worker_num + base_worker_id;

            check_node_worker_idx[worker_id].push_back(request_idx);
            this->m_node_worker_request_idx_loc_map[node_id][worker_id][request_idx] = check_node_worker_idx[worker_id].size() - 1;

            if (this->m_chunk_group_node_map[chunk_group_id] == this->m_rank)
            {
                this->m_remote_requests_to_local_map[node_id][worker_id].push_back(request_idx);
                this->m_remote_requests_to_local_idx_map[node_id][worker_id][request_idx] =
                    static_cast<int>(this->m_remote_requests_to_local_map[node_id][worker_id].size()) - 1;
            }
        }
    }
}

int CSampler::get_mem_loc_by_request_idx(int node_id, int request_idx)
{
    int file_idx = this->get_file_idx(node_id, request_idx);
    return this->m_data_manager->get_file_mem_loc(file_idx);
}

int CSampler::get_chunk_group_node_id(int chunk_group_id)
{
    return this->m_chunk_group_node_map[chunk_group_id];
}

int CSampler::get_file_idx(int node_id, int request_idx)
{
    if (request_idx == END_FLAG)
    {
        return END_FLAG;
    }
    return this->m_node_file_idxs_map[node_id][request_idx];
}

bool CSampler::CheckCurNode(int chunk_group_id)
{
    if (this->m_chunk_group_node_map[chunk_group_id] == this->m_rank)
    {
        return true;
    }
    else
    {
        return false;
    }
}

/**
 * Update relevant information after the file is read:
 * 1. Update node_file_fetched_map: Mark that the data corresponding to this request from this node has been retrieved.
 * 2. Update node_worker_fetch_queue: Mark all requests from this worker on this node to fetch data from the current node.
 */
void CSampler::UpdateAfterFetch(int node_id, int worker_id, int request_idx, int base_request_idx)
{
    this->m_node_file_fetched_map[node_id][request_idx] = true;
    if (request_idx != base_request_idx)
    {
        this->m_node_worker_fetch_queue[node_id][worker_id].push(request_idx);
    }
}

bool CSampler::is_fetched(int node_id, int request_idx)
{
    return this->m_node_file_fetched_map[node_id][request_idx];
}

bool CSampler::is_correct_request_idx(int node_id, int request_idx)
{
    if (request_idx < static_cast<int>(this->m_node_file_idxs_map[node_id].size()))
    {
        return true;
    }
    else
    {
        return false;
    }
}

/**
 * Query the index of this request from this worker on this node in m_remote_requests_to_local_map.
 */
int CSampler::get_remote_requests_to_local_map_idx(int node_id, int worker_id, int request_idx)
{
    return this->m_remote_requests_to_local_idx_map[node_id][worker_id][request_idx];
}

/**
 * Query the request_idx of this worker on this node at map_idx in m_remote_requests_to_local_map.
 */
int CSampler::get_remote_request_idx_to_local(int node_id, int worker_id, int map_idx)
{
    if (map_idx < static_cast<int>(this->m_remote_requests_to_local_map[node_id][worker_id].size()))
    {
        return this->m_remote_requests_to_local_map[node_id][worker_id][map_idx];
    }
    else
    {
        return -1;
    }
}

/**
 * Query the next request that needs to fetch data from the current node in the access sequence of
 * requests for this worker on this node, starting from request_idx.
 */
int CSampler::get_worker_next_request_idx(int node_id, int worker_id, int request_idx)
{
    int map_idx = this->get_remote_requests_to_local_map_idx(node_id, worker_id, request_idx);
    if (map_idx < static_cast<int>(this->m_remote_requests_to_local_map[node_id][worker_id].size()) - 1)
    {
        int next_request_idx = get_remote_request_idx_to_local(node_id, worker_id, map_idx + 1);
        return next_request_idx;
    }
    else
    {
        return -1;
    }
}

int CSampler::get_node_start_mem_loc(int node_id)
{
    if (node_id < this->m_nodes_num)
    {
        return this->m_node_start_mem_loc_map[node_id];
    }
    else
    {
        std::cout << "sampler get_node_start_mem_loc error,  node_id:" << node_id << " is invalid, total nodes_num is:" << this->m_nodes_num << std::endl;
        exit(0);
    }
}

int CSampler::get_worker_next_request_distance(int node_id, int worker_id, int request_idx)
{
    int next_request = this->get_worker_next_request_idx(node_id, worker_id, request_idx);
    if (next_request == -1)
    {
        return 0;
    }
    if (this->m_node_worker_request_idx_loc_map[node_id][worker_id].find(request_idx) == this->m_node_worker_request_idx_loc_map[node_id][worker_id].end())
    {
        std::cout << "!!!!error,  CSampler::get_worker_next_request_distance,node_id:" << node_id << " worker_id:" << worker_id << " request_id:" << request_idx << " is not find in node_worker_request_idx_loc_map!!!" << std::endl;
        exit(0);
    }
    int request_loc = this->m_node_worker_request_idx_loc_map[node_id][worker_id][request_idx];
    if (this->m_node_worker_request_idx_loc_map[node_id][worker_id].find(next_request) == this->m_node_worker_request_idx_loc_map[node_id][worker_id].end())
    {
        std::cout << "!!!!error,  CSampler::get_worker_next_request_distance,node_id:" << node_id << " worker_id:" << worker_id << " next_request:" << next_request << " is not find in node_worker_request_idx_loc_map!!!" << std::endl;
        exit(0);
    }
    int next_request_loc = this->m_node_worker_request_idx_loc_map[node_id][worker_id][next_request];

    int distance = next_request_loc - request_loc;
    return distance;
}

int CSampler::get_node_mem_loc_num(int node_id)
{
    if (node_id < this->m_nodes_num)
    {
        return this->m_node_mem_loc_num_map[node_id];
    }
    else
    {
        std::cout << "sampler get_node_start_mem_loc error,  node_id:" << node_id << " is invalid, total nodes_num is:" << this->m_nodes_num << std::endl;
        exit(0);
    }
}

/**
 * Pop all requests in node_worker_fetch_queue for this node and this worker that are smaller than request_idx.
 * Upon receiving a data request from this worker on this node, it indicates that the previously
 * prefetched data for this request has been used. All memory locations corresponding to this node
 * are now empty, and prefetching can continue.
 */
void CSampler::DealFetchQueue(int node_id, int worker_id, int request_idx)
{

    int prefetched_request_idx;
    if (static_cast<int>(this->m_node_worker_fetch_queue[node_id][worker_id].size()))
    {
        prefetched_request_idx = this->m_node_worker_fetch_queue[node_id][worker_id].top();
    }

    while (static_cast<int>(this->m_node_worker_fetch_queue[node_id][worker_id].size()) && prefetched_request_idx < request_idx)
    {
        int mem_loc = this->get_mem_loc_by_request_idx(node_id, prefetched_request_idx);
        this->m_mem_loc_mtx_map[node_id][mem_loc]->lock();
        this->m_node_mem_loc_last_request_idx_map[node_id][mem_loc].worker_id = -1;
        this->m_node_mem_loc_last_request_idx_map[node_id][mem_loc].request_idx = -1;
        this->m_node_worker_fetch_queue[node_id][worker_id].pop();
        this->m_mem_loc_mtx_map[node_id][mem_loc]->unlock();

        if (static_cast<int>(this->m_node_worker_fetch_queue[node_id][worker_id].size()))
        {
            prefetched_request_idx = this->m_node_worker_fetch_queue[node_id][worker_id].top();
        }
    }
}

/**
 * Mark the information of the last fetch operation from this memory location on this node.
 */
void CSampler::set_node_mem_loc_last_request_data_info(int node_id, int worker_id, int request_idx)
{
    int mem_loc = this->get_mem_loc_by_request_idx(node_id, request_idx);
    this->m_node_mem_loc_last_request_idx_map[node_id][mem_loc].worker_id = worker_id;
    this->m_node_mem_loc_last_request_idx_map[node_id][mem_loc].request_idx = request_idx;
}

/**
 * Check if the data fetched from this memory location on this node during the last fetch operation
 * has been used by this node.
 */
bool CSampler::is_last_reply_used(int node_id, int worker_id, int request_idx, int base_request_idx)
{
    int mem_loc = this->get_mem_loc_by_request_idx(node_id, request_idx);

    WorkerRequestIdx last_worker_request_idx = this->m_node_mem_loc_last_request_idx_map[node_id][mem_loc];
    if (last_worker_request_idx.worker_id == -1 && last_worker_request_idx.request_idx == -1)
    {
        return true;
    }
    return false;
}