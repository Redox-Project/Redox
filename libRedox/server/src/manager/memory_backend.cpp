#include "../../include/manager/memory_backend.h"

CMemoryBackend::CMemoryBackend(int start_mem_loc, int mem_loc_num, int worker_num, CConfiguration *configuration)
{
    this->m_start_mem_loc = start_mem_loc;
    this->m_mem_loc_num = mem_loc_num;
    this->m_worker_num = worker_num;
    this->m_configuration = configuration;
    this->m_node_prefetch_data_cache_size = configuration->get_node_prefetch_data_cache_size();
    this->m_worker_prefetch_data_cache_size = this->m_node_prefetch_data_cache_size / this->m_worker_num;
    this->Init();
}

CMemoryBackend::~CMemoryBackend()
{
}
void CMemoryBackend::Init()
{
    this->m_memory = std::vector<char *>(this->m_mem_loc_num);
    for (int mem_loc = 0; mem_loc < this->m_mem_loc_num; ++mem_loc)
    {
        this->m_mem_loc_file_idx_map.push_back(-1);
        this->m_mem_loc_file_size_map.push_back(0);
        this->m_mem_loc_status_map.push_back(BUFFER_OFF);
        std::mutex *mtx = new std::mutex;
        this->m_mem_loc_mtx_map.push_back(mtx);
        this->m_mem_loc_request_idx_map.push_back(-1);
    }

    for (int worker_id = 0; worker_id < this->m_worker_num; ++worker_id)
    {
        std::mutex *mtx = new std::mutex;
        this->m_worker_prefetch_cache_map.push_back(mtx);
    }

    this->m_worker_prefetch_data_cache = std::vector<std::unordered_map<int, char *>>(this->m_worker_num);
    this->m_worker_prefetch_data_size_map = std::vector<std::unordered_map<int, int>>(this->m_worker_num);
    this->m_worker_prefetch_data_index_map = std::vector<std::unordered_map<int, int>>(this->m_worker_num);
    this->m_worker_prefetch_data_label_map = std::vector<std::unordered_map<int, int>>(this->m_worker_num);
}

int CMemoryBackend::convertGlobal2LocalMemLoc(int global_mem_loc)
{
    if (global_mem_loc >= this->m_start_mem_loc && global_mem_loc < this->m_mem_loc_num + this->m_start_mem_loc)
    {
        return global_mem_loc - this->m_start_mem_loc;
    }
    else
    {
        std::cout << "memory backend convertGlobal2LocalMemLoc error, global_mem_loc : " << global_mem_loc << " is invalid, node_start_mem_loc is : " << this->m_start_mem_loc
                  << " node_mem_loc_num is " << this->m_mem_loc_num << std::endl;
        exit(0);
    }
}
/**
 * Checks if the specified memory location is cached with data.
 * If mem_loc_request_idx is set for this memory location, it also verifies if request_idx equals mem_loc_request_idx.
 * If the result is true, sets the status of this memory location to BUFFER_USING to prevent other workers from reading the data at this memory location.
 */

bool CMemoryBackend::CheckMemOn(int global_mem_loc, int request_idx, bool is_use)
{
    int mem_loc = this->convertGlobal2LocalMemLoc(global_mem_loc);
    if (this->m_mem_loc_request_idx_map[mem_loc] != -1)
    {
        if (request_idx != this->m_mem_loc_request_idx_map[mem_loc])
        {
            return false;
        }
    }

    if (this->m_mem_loc_status_map[mem_loc] == BUFFER_ON)
    {
        if (is_use == true)
        {
            this->m_mem_loc_status_map[mem_loc] = BUFFER_USING;
        }
        return true;
    }
    else
    {
        return false;
    }
}

/**
 * Checks if the specified memory location does not cache any data.
 */
bool CMemoryBackend::CheckMemOff(int global_mem_loc)
{
    int mem_loc = this->convertGlobal2LocalMemLoc(global_mem_loc);
    this->m_mem_loc_mtx_map[mem_loc]->lock();
    int status = this->m_mem_loc_status_map[mem_loc];
    bool result = false;
    if (status == BUFFER_OFF)
    {
        result = true;
    }
    this->m_mem_loc_mtx_map[mem_loc]->unlock();
    return result;
}

/**
 * Retrieves the file_idx of the data cached in this memory location.
 */
int CMemoryBackend::get_mem_loc_file_idx(int global_mem_loc)
{
    int mem_loc = this->convertGlobal2LocalMemLoc(global_mem_loc);
    return this->m_mem_loc_file_idx_map[mem_loc];
}

/**
 * Reads the data cached in this memory location and releases the memory space.
 */
void CMemoryBackend::get(int global_mem_loc, char *dst, bool is_remove)
{
    int mem_loc = this->convertGlobal2LocalMemLoc(global_mem_loc);
    unsigned long file_size = this->m_mem_loc_file_size_map[mem_loc];
    memcpy(dst, this->m_memory[mem_loc], file_size);
    this->m_mem_loc_request_idx_map[mem_loc] = -1;
    if (is_remove == true)
    {
        delete[] this->m_memory[mem_loc];
        this->m_memory[mem_loc] = nullptr;
        this->m_mem_loc_status_map[mem_loc] = BUFFER_OFF;
        this->m_mem_loc_file_idx_map[mem_loc] = -1;
        this->m_mem_loc_file_size_map[mem_loc] = -1;
    }
    else
    {
        this->m_mem_loc_status_map[mem_loc] = BUFFER_ON;
    }
}

// Cache file into the target memory location.
bool CMemoryBackend::CacheFile(int global_mem_loc, FileInfo *file_info)
{
    int mem_loc = this->convertGlobal2LocalMemLoc(global_mem_loc);
    this->m_mem_loc_mtx_map[mem_loc]->lock();
    this->m_memory[mem_loc] = new char[file_info->file_size];
    memcpy(this->m_memory[mem_loc], file_info->file_content, file_info->file_size);
    this->m_mem_loc_file_idx_map[mem_loc] = file_info->cache_file_idx;
    this->m_mem_loc_file_size_map[mem_loc] = file_info->file_size;
    this->m_mem_loc_status_map[mem_loc] = BUFFER_ON;
    this->m_mem_loc_request_idx_map[mem_loc] = file_info->request_idx;
    this->m_mem_loc_mtx_map[mem_loc]->unlock();
    return true;
}

void CMemoryBackend::lock_mem_loc(int global_mem_loc)
{
    int mem_loc = this->convertGlobal2LocalMemLoc(global_mem_loc);
    this->m_mem_loc_mtx_map[mem_loc]->lock();
}

void CMemoryBackend::unlock_mem_loc(int global_mem_loc)
{
    int mem_loc = this->convertGlobal2LocalMemLoc(global_mem_loc);
    this->m_mem_loc_mtx_map[mem_loc]->unlock();
}

void CMemoryBackend::set_mem_loc_info(int global_mem_loc, int file_idx, int file_size, int buffer_status)
{
    int mem_loc = this->convertGlobal2LocalMemLoc(global_mem_loc);
    this->m_mem_loc_file_idx_map[mem_loc] = file_idx;
    this->m_mem_loc_file_size_map[mem_loc] = file_size;
    this->m_mem_loc_status_map[mem_loc] = buffer_status;
}

int CMemoryBackend::get_mem_loc_status(int global_mem_loc)
{
    int mem_loc = this->convertGlobal2LocalMemLoc(global_mem_loc);
    return this->m_mem_loc_status_map[mem_loc];
}

/**
 * Dynamically allocates memory space of size file_size for the specified memory location.
 */
char *CMemoryBackend::AllocateMemorySpace(int global_mem_loc, unsigned long file_size)
{
    int mem_loc = this->convertGlobal2LocalMemLoc(global_mem_loc);
    this->m_memory[mem_loc] = new char[file_size];
    return this->m_memory[mem_loc];
}

int CMemoryBackend::get_worker_reset_prefetched_data_cache_num(int worker_id)
{
    return this->m_worker_prefetch_data_cache_size - this->m_worker_prefetch_data_cache[worker_id].size();
}

void CMemoryBackend::CachePrefetchedData(int worker_id, FileInfo *file_info)
{
    this->m_worker_prefetch_cache_map[worker_id]->lock();
    int request_idx = file_info->request_idx;
    if (this->m_worker_prefetch_data_cache[worker_id].find(request_idx) == this->m_worker_prefetch_data_cache[worker_id].end())
    {
        this->m_worker_prefetch_data_cache[worker_id][request_idx] = new char[file_info->file_size];
        memcpy(this->m_worker_prefetch_data_cache[worker_id][request_idx], file_info->file_content, file_info->file_size);
        this->m_worker_prefetch_data_index_map[worker_id][request_idx] = file_info->cache_file_idx;
        this->m_worker_prefetch_data_size_map[worker_id][request_idx] = file_info->file_size;
        this->m_worker_prefetch_data_label_map[worker_id][request_idx] = file_info->label_index;
    }
    else
    {
        std::cout << "error: memory backend cache prefetched data failed, worker id is:" << worker_id << " data with request_id:" << file_info->request_idx
                  << " has already cached in memory, cached file index is :"
                  << this->m_worker_prefetch_data_index_map[worker_id][request_idx] << std::endl;
        exit(0);
    }
    this->m_worker_prefetch_cache_map[worker_id]->unlock();
}

void CMemoryBackend::get_prefecthed_data(int worker_id, FileInfo *file_info)
{

    this->m_worker_prefetch_cache_map[worker_id]->lock();
    int request_idx = file_info->request_idx;
    auto cache_iter = this->m_worker_prefetch_data_cache[worker_id].find(request_idx);
    if (cache_iter != this->m_worker_prefetch_data_cache[worker_id].end())
    {
        file_info->cache_file_idx = this->m_worker_prefetch_data_index_map[worker_id][request_idx];
        file_info->label_index = this->m_worker_prefetch_data_label_map[worker_id][request_idx];
        unsigned long file_size = this->m_worker_prefetch_data_size_map[worker_id][request_idx];
        file_info->file_size = file_size;
        file_info->file_content = new char[file_size];
        memcpy(file_info->file_content, this->m_worker_prefetch_data_cache[worker_id][request_idx], file_size);
        delete[] this->m_worker_prefetch_data_cache[worker_id][request_idx];
        this->m_worker_prefetch_data_cache[worker_id][request_idx] = nullptr;
        this->m_worker_prefetch_data_cache[worker_id].erase(cache_iter);
        auto data_size_iter = this->m_worker_prefetch_data_size_map[worker_id].find(request_idx);
        this->m_worker_prefetch_data_size_map[worker_id].erase(data_size_iter);
        auto data_idx_iter = this->m_worker_prefetch_data_index_map[worker_id].find(request_idx);
        this->m_worker_prefetch_data_index_map[worker_id].erase(data_idx_iter);
        auto data_label_iter = this->m_worker_prefetch_data_label_map[worker_id].find(request_idx);
        this->m_worker_prefetch_data_label_map[worker_id].erase(data_label_iter);
    }
    this->m_worker_prefetch_cache_map[worker_id]->unlock();
}

void CMemoryBackend::new_epoch()
{
    for (int worker_id = 0; worker_id < this->m_worker_num; ++worker_id)
    {
        if (this->m_worker_prefetch_data_cache[worker_id].size() != 0)
        {
            std::cout << "error: memory backend new epoch failed, the prefetched cache for worker: " << worker_id
                      << " is not empry, data num is:" << this->m_worker_prefetch_data_cache[worker_id].size() << std::endl;
            exit(0);
        }
        if (this->m_worker_prefetch_data_size_map[worker_id].size() != 0)
        {
            std::cout << "error: memory backend new epoch failed, the prefetched data_size cache for worker: " << worker_id
                      << " is not empry,data num is:" << this->m_worker_prefetch_data_size_map[worker_id].size() << std::endl;
            exit(0);
        }
        if (this->m_worker_prefetch_data_index_map[worker_id].size() != 0)
        {
            std::cout << "error: memory backend new epoch failed, the prefetched data_index cache for worker: " << worker_id
                      << " is not empry,data num is:" << this->m_worker_prefetch_data_index_map[worker_id].size() << std::endl;
            exit(0);
        }
        if (this->m_worker_prefetch_data_label_map[worker_id].size() != 0)
        {
            std::cout << "error: memory backend new epoch failed, the prefetched data_label cache for worker: " << worker_id
                      << " is not empry,data num is:" << this->m_worker_prefetch_data_label_map[worker_id].size() << std::endl;
            exit(0);
        }
    }
}

int CMemoryBackend::get_worker_prefetch_cache_size()
{
    return this->m_worker_prefetch_data_cache_size;
}
