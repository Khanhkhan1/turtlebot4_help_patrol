// Persistent helper for Gazebo (Ignition Fortress) world services: one process, many requests,
// instead of one `ign service` CLI call (~0.3 s of Ruby start-up) per request.
// stdin, one command per line:
//   pose <world> <model> x y z qx qy qz qw
//   remove <world> <model>
//   create <world> <sdf_file> <name> x y z qx qy qz qw
// stdout: "ok" or "fail" per line.
#include <ignition/msgs.hh>
#include <ignition/transport/Node.hh>
#include <iostream>
#include <sstream>
#include <string>

int main() {
  ignition::transport::Node node;
  std::string line;
  const unsigned int timeout = 3000;
  while (std::getline(std::cin, line)) {
    std::istringstream in(line);
    std::string cmd, world;
    in >> cmd >> world;
    bool result = false, executed = false;
    ignition::msgs::Boolean rep;
    if (cmd == "pose") {
      std::string name; double x, y, z, qx, qy, qz, qw;
      in >> name >> x >> y >> z >> qx >> qy >> qz >> qw;
      ignition::msgs::Pose req;
      req.set_name(name);
      req.mutable_position()->set_x(x); req.mutable_position()->set_y(y); req.mutable_position()->set_z(z);
      req.mutable_orientation()->set_x(qx); req.mutable_orientation()->set_y(qy);
      req.mutable_orientation()->set_z(qz); req.mutable_orientation()->set_w(qw);
      executed = node.Request("/world/" + world + "/set_pose", req, timeout, rep, result);
    } else if (cmd == "remove") {
      std::string name; in >> name;
      ignition::msgs::Entity req;
      req.set_name(name); req.set_type(ignition::msgs::Entity::MODEL);
      executed = node.Request("/world/" + world + "/remove", req, timeout, rep, result);
    } else if (cmd == "create") {
      std::string file, name; double x, y, z, qx, qy, qz, qw;
      in >> file >> name >> x >> y >> z >> qx >> qy >> qz >> qw;
      ignition::msgs::EntityFactory req;
      req.set_sdf_filename(file); req.set_name(name); req.set_allow_renaming(false);
      auto *p = req.mutable_pose();
      p->mutable_position()->set_x(x); p->mutable_position()->set_y(y); p->mutable_position()->set_z(z);
      p->mutable_orientation()->set_x(qx); p->mutable_orientation()->set_y(qy);
      p->mutable_orientation()->set_z(qz); p->mutable_orientation()->set_w(qw);
      executed = node.Request("/world/" + world + "/create", req, 10000, rep, result);
    }
    std::cout << ((executed && result && rep.data()) ? "ok" : "fail") << std::endl;
  }
  return 0;
}
