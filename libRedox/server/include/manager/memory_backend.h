
// Memory management backend in Redox.

#ifndef MEMORY_BACKEND_H
#define MEMORY_BACKEND_H
#include "../../../local_communication/include/msg_info.h"
#include "../utils/util.h"
#include "../../configure/include/configuration.h"

class CMemoryBackend
{
public:
    CMemoryBackend(int start_mem_loc, int mem_loc_num, int worker_num, CConfiguration *configuration);
    ~CMemoryBackend();

    bool CheckMemOn(int global_mem_loc, int request_idx = -1, bool is_use = true);
    bool CheckMemOff(int global_mem_loc);
    bool CacheFile(int global_mem_loc, FileInfo *file_info);
    char *AllocateMemorySpace(int global_mem_loc, unsigned long file_size);

    void CachePrefetchedData(int worker_id, FileInfo *file_info);
    void get_prefecthed_data(int worker_id, FileInfo *file_info);

    void get(int global_mem_loc, char *dst, bool is_remove = true);
    int get_mem_loc_status(int global_mem_loc);
    int get_mem_loc_file_idx(int global_mem_loc);
    void set_mem_loc_info(int global_mem_loc, int file_idx, int file_size, int buffer_status);

    int get_worker_reset_prefetched_data_cache_num(int worker_id);

    void lock_mem_loc(int global_mem_loc);
    void unlock_mem_loc(int global_mem_loc);
    void new_epoch();
    int get_worker_prefetch_cache_size();

private:
    int m_start_mem_loc; // Start memmory location of current node in the global memory
    int m_mem_loc_num;   // Number of memmory locations;
    int m_worker_num;
    int m_worker_prefetch_data_cache_size;
    int m_node_prefetch_data_cache_size;
    CConfiguration *m_configuration;

    std::vector<char *> m_memory;          // <memory location, cached data>
    std::vector<int> m_mem_loc_status_map; // Status of each memory location: BUFFER_ON(25), BUFFER_OFF(26), BUFFER_USING(27)
    std::vector<int> m_mem_loc_file_idx_map;     // File index of the data cached in each memory location.
    std::vector<int> m_mem_loc_file_size_map;    // File size of the data cached in each memory location.
    std::vector<int> m_mem_loc_request_idx_map;  // The request_idx triggering a memory miss for each memory location. Ensure that when a memory miss occurs at this location, the data at this location can only be read by the request triggering the memory miss.
    std::vector<std::mutex *> m_mem_loc_mtx_map; // Mutex of each memory location.

    std::vector<std::unordered_map<int, char *>> m_worker_prefetch_data_cache;
    std::vector<std::unordered_map<int, int>> m_worker_prefetch_data_size_map;
    std::vector<std::unordered_map<int, int>> m_worker_prefetch_data_index_map;
    std::vector<std::unordered_map<int, int>> m_worker_prefetch_data_label_map;
    std::vector<std::mutex *> m_worker_prefetch_cache_map;
    void Init();
    int convertGlobal2LocalMemLoc(int global_mem_loc);
};

#endif