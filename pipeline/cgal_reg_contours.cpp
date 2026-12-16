#include <iostream>
#include <vector>
#include <string>
#include <sstream>
#include <iomanip>
#include <CGAL/Simple_cartesian.h>
#include <CGAL/Shape_regularization/regularize_contours.h>

using Kernel = CGAL::Simple_cartesian<double>;
using Point_2 = Kernel::Point_2;
using Contour = std::vector<Point_2>;
namespace SR = CGAL::Shape_regularization::Contours;

int main(int argc, char** argv) {
    bool use_multi = (argc <= 1 || std::string(argv[1]) == "multi");
    double max_off = (argc > 2) ? std::stod(argv[2]) : 0.55;
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);
    std::cout << std::fixed << std::setprecision(4);

    std::string line;
    while (std::getline(std::cin, line)) {
        if (line.empty()) continue;
        std::istringstream iss(line);
        int n = 0;
        iss >> n;
        Contour pts;
        pts.reserve(n);
        for (int i = 0; i < n; ++i) {
            double x, y;
            iss >> x >> y;
            pts.emplace_back(x, y);
        }
        Contour out;
        try {
            if (pts.size() >= 3) {
                auto params = CGAL::parameters::maximum_offset(max_off);
                if (use_multi) {
                    SR::Multiple_directions_2<Kernel, Contour> dirs(pts, true);
                    SR::regularize_closed_contour(pts, dirs, std::back_inserter(out), params);
                } else {
                    SR::Longest_direction_2<Kernel, Contour> dirs(pts, true);
                    SR::regularize_closed_contour(pts, dirs, std::back_inserter(out), params);
                }
            }
        } catch (...) {
            out = pts;
        }
        if (out.size() < 3) out = pts;
        std::cout << out.size();
        for (const auto& p : out) std::cout << " " << p.x() << " " << p.y();
        std::cout << "\n";
    }
    return 0;
}
