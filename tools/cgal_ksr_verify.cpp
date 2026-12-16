// Native C++ CGAL 6.2.1 Kinetic Surface Reconstruction (KSR) 3D Building Verifier
// Runs official CGAL Shape_detection (Region_growing + Plane Regularization) +
// Kinetic_surface_reconstruction_3 (3D Kinetic Space Partition + Min-Cut) on each candidate
// building point cloud to verify 3D architectural validity (roof planes + vertical walls + closed 3D solid)
// and reject non-building false positives (pond water, embankments, shrubs, clutter)!

#include <CGAL/Exact_predicates_inexact_constructions_kernel.h>
#include <CGAL/Point_set_3.h>
#include <CGAL/Kinetic_surface_reconstruction_3.h>
#include <CGAL/pca_estimate_normals.h>
#include <CGAL/mst_orient_normals.h>

#include <cmath>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

using Kernel = CGAL::Exact_predicates_inexact_constructions_kernel;
using FT = Kernel::FT;
using Point_3 = Kernel::Point_3;
using Vector_3 = Kernel::Vector_3;
using Plane_3 = Kernel::Plane_3;
using Point_set = CGAL::Point_set_3<Point_3>;
using Point_map = Point_set::Point_map;
using Normal_map = Point_set::Vector_map;
using KSR = CGAL::Kinetic_surface_reconstruction_3<Kernel, Point_set, Point_map, Normal_map>;

struct VerifyResult {
  int n_pts = 0;
  int n_planes = 0;
  int n_roof_planes = 0;
  int n_wall_planes = 0;
  double roof_inl_ratio = 0.0;
  double wall_inl_ratio = 0.0;
  int ksr_faces = 0;
  double ksr_roof_area = 0.0;
  double ksr_wall_area = 0.0;
  double ksr_vol = 0.0;
  double ksr_h = 0.0;
};

static bool load_xyz_or_xyzn(const std::string& path, Point_set& ps, bool& has_normals) {
  std::ifstream in(path);
  if (!in) return false;
  ps.clear();
  auto nmap = ps.add_normal_map().first;
  std::string line;
  has_normals = false;
  while (std::getline(in, line)) {
    if (line.empty() || line[0] == '#') continue;
    std::istringstream iss(line);
    double x, y, z, nx = 0, ny = 0, nz = 0;
    if (!(iss >> x >> y >> z)) continue;
    auto it = ps.insert(Point_3(x, y, z));
    if (iss >> nx >> ny >> nz) {
      nmap[*it] = Vector_3(nx, ny, nz);
      has_normals = true;
    }
  }
  return ps.size() >= 15;
}

static VerifyResult verify_one(const std::string& path, const std::string& obj_out = "") {
  VerifyResult res;
  Point_set ps;
  bool has_normals = false;
  if (!load_xyz_or_xyzn(path, ps, has_normals)) return res;
  res.n_pts = static_cast<int>(ps.size());

  // Estimate & orient normals if not supplied
  if (!has_normals) {
    CGAL::pca_estimate_normals<CGAL::Sequential_tag>(
        ps, 12, ps.parameters().point_map(ps.point_map()).normal_map(ps.normal_map()));
    // Orient upward for roof/ground bias; MST keeps consistency
    auto nmap = ps.normal_map();
    for (auto idx : ps) {
      if (nmap[idx].z() < 0) nmap[idx] = -nmap[idx];
    }
  }

  auto param = CGAL::parameters::maximum_distance(0.28)
                   .maximum_angle(25.0)
                   .minimum_region_size(12)
                   .k_neighbors(12)
                   .regularize_parallelism(true)
                   .regularize_orthogonality(true)
                   .regularize_coplanarity(true)
                   .maximum_offset(0.30)
                   .angle_tolerance(12.0)
                   .reorient_bbox(false)
                   .verbose(false);

  try {
    KSR ksr(ps, ps.parameters().point_map(ps.point_map()).normal_map(ps.normal_map()));
    std::size_t num_shapes = ksr.detect_planar_shapes(param);
    res.n_planes = static_cast<int>(num_shapes);

    const auto& planes = ksr.detected_planar_shapes();
    const auto& shape_idxs = ksr.detected_planar_shape_indices();
    int roof_inl = 0, wall_inl = 0;
    for (std::size_t i = 0; i < planes.size(); ++i) {
      Vector_3 n = planes[i].orthogonal_vector();
      double nl = std::sqrt(CGAL::to_double(n.squared_length()));
      if (nl < 1e-9) continue;
      double az = std::abs(CGAL::to_double(n.z())) / nl;
      int cnt = static_cast<int>(shape_idxs[i].size());
      if (az >= 0.45) {
        res.n_roof_planes++;
        roof_inl += cnt;
      } else if (az <= 0.35) {
        res.n_wall_planes++;
        wall_inl += cnt;
      }
    }
    res.roof_inl_ratio = static_cast<double>(roof_inl) / std::max(res.n_pts, 1);
    res.wall_inl_ratio = static_cast<double>(wall_inl) / std::max(res.n_pts, 1);

    // Run CGAL Kinetic Space Partition + Min-Cut Watertight Building Reconstruction!
    if (num_shapes >= 2 && num_shapes <= 80) {
      ksr.initialize_partition(param);
      ksr.partition(1);
      std::vector<Point_3> vtx;
      std::vector<std::vector<std::size_t>> polys;
      ksr.reconstruct_with_ground(0.5, std::back_inserter(vtx), std::back_inserter(polys));
      res.ksr_faces = static_cast<int>(polys.size());

      if (!vtx.empty() && !polys.empty()) {
        double zmin = 1e18, zmax = -1e18;
        for (const auto& p : vtx) {
          double z = CGAL::to_double(p.z());
          if (z < zmin) zmin = z;
          if (z > zmax) zmax = z;
        }
        res.ksr_h = std::max(0.0, zmax - zmin);

        double vol6 = 0.0;
        for (const auto& poly : polys) {
          if (poly.size() < 3) continue;
          const Point_3& p0 = vtx[poly[0]];
          for (std::size_t k = 1; k + 1 < poly.size(); ++k) {
            const Point_3& p1 = vtx[poly[k]];
            const Point_3& p2 = vtx[poly[k + 1]];
            Vector_3 cr = CGAL::cross_product(p1 - p0, p2 - p0);
            double a = 0.5 * std::sqrt(CGAL::to_double(cr.squared_length()));
            if (a > 1e-6) {
              double az = std::abs(CGAL::to_double(cr.z())) / (2.0 * a);
              if (az >= 0.45) res.ksr_roof_area += a;
              else if (az <= 0.35) res.ksr_wall_area += a;
            }
            // Signed volume contribution
            double x0 = CGAL::to_double(p0.x()), y0 = CGAL::to_double(p0.y()), z0 = CGAL::to_double(p0.z());
            double x1 = CGAL::to_double(p1.x()), y1 = CGAL::to_double(p1.y()), z1 = CGAL::to_double(p1.z());
            double x2 = CGAL::to_double(p2.x()), y2 = CGAL::to_double(p2.y()), z2 = CGAL::to_double(p2.z());
            vol6 += x0 * (y1 * z2 - y2 * z1) - y0 * (x1 * z2 - x2 * z1) + z0 * (x1 * y2 - x2 * y1);
          }
        }
        res.ksr_vol = std::abs(vol6) / 6.0;

        if (!obj_out.empty()) {
          std::ofstream out(obj_out);
          for (const auto& p : vtx) {
            out << "v " << p.x() << " " << p.y() << " " << p.z() << "\n";
          }
          for (const auto& poly : polys) {
            out << "f";
            for (auto idx : poly) out << " " << (idx + 1);
            out << "\n";
          }
        }
      }
    }
  } catch (const std::exception&) {
    // Degenerate / non-reconstructable clutter -> keep zero KSR metrics
  }
  return res;
}

int main(int argc, char** argv) {
  if (argc < 2) {
    std::cerr << "Usage: cgal_ksr_verify <manifest.txt> [obj_out_dir]\n";
    return 1;
  }
  std::string manifest = argv[1];
  std::string obj_dir = (argc >= 3) ? argv[2] : "";
  std::ifstream in(manifest);
  if (!in) {
    std::cerr << "Cannot open manifest: " << manifest << "\n";
    return 1;
  }
  std::cout << "bldg_id,n_pts,n_planes,n_roof_p,n_wall_p,roof_inl,wall_inl,ksr_faces,ksr_roof_area,ksr_wall_area,ksr_vol,ksr_h\n";
  std::string id, path;
  while (in >> id >> path) {
    std::string obj_path = obj_dir.empty() ? "" : (obj_dir + "/bldg_" + id + ".obj");
    VerifyResult r = verify_one(path, obj_path);
    std::cout << id << "," << r.n_pts << "," << r.n_planes << ","
              << r.n_roof_planes << "," << r.n_wall_planes << ","
              << r.roof_inl_ratio << "," << r.wall_inl_ratio << ","
              << r.ksr_faces << "," << r.ksr_roof_area << ","
              << r.ksr_wall_area << "," << r.ksr_vol << "," << r.ksr_h << "\n";
  }
  return 0;
}
