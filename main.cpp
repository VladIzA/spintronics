#include <iostream>
#include <fstream>
#include <vector>
#include <cmath>
#include <random>
#include <iomanip>
#include <execution>
#include <filesystem>
#include <omp.h>

namespace fs = std::filesystem;

struct Config {
    int n = 30;
    double J = 1.0;
    double K = 0.1;
    double D = 0.01;
    double Hx = 0, Hy = 0, Hz = 0.01;
    double dt = 0.01;
    int total_steps = 200000;
    int save_interval = 100;
    double alpha = 0.01;
    double gamma = 1.0;

    std::string folder_name = "output";
};

struct Vector {
    double x, y, z;

    Vector(double x_ = 0, double y_ = 0, double z_ = 0) : x(x_), y(y_), z(z_) {}

    Vector operator+(const Vector& v) const { return {x + v.x, y + v.y, z + v.z}; }
    Vector operator-(const Vector& v) const { return {x - v.x, y - v.y, z - v.z}; }
    Vector operator*(double s) const { return {x * s, y * s, z * s}; }
    Vector operator/(double s) const { return {x / s, y / s, z / s}; }
    Vector operator-() const { return {-x, -y, -z}; }

    Vector cross(const Vector& v) const {
        return {y * v.z - z * v.y, z * v.x - x * v.z, x * v.y - y * v.x};
    }

    double norm() const { return std::sqrt(x*x + y*y + z*z); }

    Vector normalized() const {
        double n = norm();
        return n > 1e-12 ? *this / n : Vector(0, 0, 1);
    }

    static Vector zero() { return {0, 0, 0}; }
    static Vector one_z() { return {0, 0, 1}; }
};

class MagneticLattice {
private:
    int n, total;
    std::vector<Vector> spins;
    std::vector<Vector> fields;
    static thread_local std::uniform_real_distribution<double> uniform;
public:
    MagneticLattice(int size) : n(size), total(size * size),
                                spins(total, Vector::one_z()),
                                fields(total, Vector::zero()) {}

    int idx(int i, int j) const {
        i = (i % n + n) % n;
        j = (j % n + n) % n;
        return i * n + j;
    }

    const Vector& spin(int i, int j) const { return spins[idx(i, j)]; }

    void initialize(int seed = 42) {
        #pragma omp parallel
        {
            int thread_id = omp_get_thread_num();
            unsigned thread_seed = seed + thread_id * 9973;
            std::mt19937 local_rng(thread_seed);
            std::uniform_real_distribution<double> dist_uniform(-1, 1);

            #pragma omp for
            for (int i = 0; i < total; ++i) {
                Vector v(dist_uniform(local_rng),
                         dist_uniform(local_rng),
                         dist_uniform(local_rng));
                spins[i] = v.normalized();
            }
        }
    }

    Vector calculate_field(int i, int j, const std::vector<Vector>& spin_config,
                           const Config& config) const {
        Vector field(0, 0, 0);
        int center = idx(i, j);
        const Vector& s0 = spin_config[center];

        // Exchange
        Vector exchange = spin_config[idx(i+1, j)] + spin_config[idx(i-1, j)] +
                          spin_config[idx(i, j+1)] + spin_config[idx(i, j-1)];
        field = field + exchange * config.J;

        // Anisotropy
        field.z += config.K * s0.z;

        // Dipole-dipole
        if (config.D != 0.0) {
            Vector dipole_field(0, 0, 0);

            for (int ni = 0; ni < n; ++ni) {
                for (int nj = 0; nj < n; ++nj) {
                    if (ni == i && nj == j) continue;

                    const Vector& sj = spin_config[idx(ni, nj)];

                    int di = ni - i;
                    int dj = nj - j;

                    if (di > n/2) di -= n;
                    else if (di < -n/2) di += n;

                    if (dj > n/2) dj -= n;
                    else if (dj < -n/2) dj += n;

                    double dx = di;
                    double dy = dj;

                    double r = std::sqrt(dx*dx + dy*dy);
                    if (r < 1e-12) continue;

                    double r3 = r*r*r;
                    double r5 = r3*r*r;

                    double dot_sr = sj.x*dx + sj.y*dy;

                    dipole_field.x += (3.0 * dot_sr * dx / r5 - sj.x / r3);
                    dipole_field.y += (3.0 * dot_sr * dy / r5 - sj.y / r3);
                    dipole_field.z += -sj.z / r3;
                }
            }

            field = field + dipole_field * config.D;
        }

        field = field + Vector(config.Hx, config.Hy, config.Hz);

        return field;
    }

    void calculate_fields(const std::vector<Vector>& spin_config,
                          std::vector<Vector>& eff_fields, const Config& config) {
        #pragma omp parallel for
        for (int idx = 0; idx < total; ++idx) {
            int i = idx / n;
            int j = idx % n;
            eff_fields[idx] = calculate_field(i, j, spin_config, config);
        }
    }

    Vector LLG(const Vector& s, const Vector& h, const Config& config) const {
        Vector t1 = s.cross(h);
        Vector t2 = s.cross(t1) * config.alpha;
        return -(t1 + t2) * config.gamma / (1.0 + config.alpha * config.alpha);
    }

    void step_rk4(double dt, const Config& config) {
        std::vector<Vector> k1(total), k2(total), k3(total), k4(total);
        std::vector<Vector> y1(total), y2(total), y3(total);
        std::vector<Vector> h1(total), h2(total), h3(total);

        calculate_fields(spins, fields, config);
        #pragma omp parallel for
        for (int i = 0; i < total; ++i) {
            k1[i] = LLG(spins[i], fields[i], config);
            y1[i] = spins[i] + k1[i] * (dt / 2.0);
        }

        calculate_fields(y1, h1, config);
        #pragma omp parallel for
        for (int i = 0; i < total; ++i) {
            k2[i] = LLG(y1[i], h1[i], config);
            y2[i] = spins[i] + k2[i] * (dt / 2.0);
        }

        calculate_fields(y2, h2, config);
        #pragma omp parallel for
        for (int i = 0; i < total; ++i) {
            k3[i] = LLG(y2[i], h2[i], config);
            y3[i] = spins[i] + k3[i] * dt;
        }

        calculate_fields(y3, h3, config);
        #pragma omp parallel for
        for (int i = 0; i < total; ++i) {
            k4[i] = LLG(y3[i], h3[i], config);
        }

        #pragma omp parallel for
        for (int i = 0; i < total; ++i) {
            Vector delta = (k1[i] + k2[i] * 2.0 + k3[i] * 2.0 + k4[i]) * (dt / 6.0);
            spins[i] = (spins[i] + delta).normalized();
        }
    }

    void save_txt(const std::string& filename) const {
        std::ofstream file(filename);
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < n; ++j) {
                const Vector& s = spin(i, j);
                file << i << " " << j << " " << std::setprecision(10) << s.x << " " << s.y << " " << s.z << "\n";
            }
        }
    }
};

class Simulation {
private:
    Config config;
    MagneticLattice lattice;

public:
    void save_config() {
        std::string output_dir = config.folder_name;
        std::ofstream file(output_dir + "/config.txt");
        file << "n = " << config.n << "\n";
        file << "J = " << config.J << "\n";
        file << "K = " << config.K << "\n";
        file << "D = " << config.D << "\n";
        file << "Hx = " << config.Hx << "\n";
        file << "Hy = " << config.Hy << "\n";
        file << "Hz = " << config.Hz << "\n";
        file << "dt = " << config.dt << "\n";
        file << "total_steps = " << config.total_steps << "\n";
        file << "save_interval = " << config.save_interval << "\n";
        file << "alpha = " << config.alpha << "\n";
        file << "gamma = " << config.gamma << "\n";
    }

    Simulation(const Config& conf) : config(conf), lattice(conf.n) {
        std::string output_dir = config.folder_name;
        fs::create_directories(output_dir);
        save_config();
        lattice.initialize(42);
    }

    void run() {
        std::string output_dir = config.folder_name;

        for (int step = 0; step <= config.total_steps; ++step) {
            lattice.step_rk4(config.dt, config);

            if (step % config.save_interval == 0) {
                double time = step * config.dt;
                std::string name = output_dir + "/step_" + std::to_string(step);
                lattice.save_txt(name + ".txt");

                if (step % (10 * config.save_interval) == 0) {
                    std::cout << config.folder_name << ": Step: " << std::setw(6) << step << "/" << config.total_steps
                              << "  t=" << std::fixed << std::setprecision(2) << time << "\n";
                }
            }
        }
        lattice.save_txt(output_dir + "/final.txt");
    }
};

int main() {

    std::vector<Config> configs;


    Config config0;
    config0.K = 0.1;
    config0.D = 0.01;
    config0.Hz = 0.0;
    config0.folder_name = "output_0";
    //configs.push_back(config0);


    Config config1;
    config1.K = 0.1;
    config1.D = 0.01;
    config1.Hz = 0.01;
    config1.folder_name = "output_1";
    //configs.push_back(config1);

    /*
    Config config2 = config1;
    config2.K = 0.1;
    config2.D = 0.01;
    config2.Hz = -0.01;
    config2.folder_name = "output_2";
    configs.push_back(config2);

    Config config3 = config1;
    config3.K = 0.1;
    config3.D = 0.05;
    config3.Hz = 0.00;
    config3.folder_name = "output_3";
    configs.push_back(config3);

    Config config4 = config1;
    config4.K = 0.3;
    config4.D = 0.01;
    config4.Hz = 0.00;
    config4.folder_name = "output_4";
    configs.push_back(config4);

    Config config5 = config1;
    config5.K = 0.3;
    config5.D = 0.05;
    config5.Hz = 0.00;
    config5.folder_name = "output_5";
    configs.push_back(config5);

    Config config6 = config1;
    config6.K = 0.1;
    config6.D = 0.01;
    config6.Hz = 0.05;
    config6.folder_name = "output_6";
    configs.push_back(config6);


    Config config7 = config1;
    config7.K = -0.3;
    config7.D = 0.01;
    config7.Hz = 0.05;
    config7.folder_name = "output_7";
    configs.push_back(config7);

    Config config8 = config1;
    config8.K = -0.3;
    config8.D = 0.01;
    config8.Hz = -0.05;
    config8.folder_name = "output_8";
    configs.push_back(config8);

     */

    Config config9 = config1;
    config9.K = 0.6;
    config9.D = 0.02;
    config9.Hz = 0.05;
    config9.folder_name = "output_9";
    configs.push_back(config9);

    for (auto& config : configs) {
        Simulation sim(config);
        sim.run();
        std::cout << "Done: " << config.folder_name << std::endl;
    }

    return 0;
}