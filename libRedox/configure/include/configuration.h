#ifndef CONFIGURATION_H
#define CONFIGURATION_H

#include <string>
#include <libconfig.h++>
#include <unordered_map>

class CConfiguration
{
public:
    explicit CConfiguration(const std::string &config_path);

    std::string get_string_entry(const std::string &key);

    int get_int_entry(const std::string &key);

    bool get_bool_entry(const std::string &key);

    void get_node_ip_port(std::unordered_map<int, std::unordered_map<std::string, std::string>> *ip_port_info);

    int get_node_prefetch_data_cache_size();
    bool get_is_prefetch();
    bool get_is_cache_last_file();
    bool get_is_optimal_chunk_selection();

    int get_model_bandwidth();
    int get_network_bandwidth();

private:
    libconfig::Config cfg;

    bool profiling_enabled;
};

#endif