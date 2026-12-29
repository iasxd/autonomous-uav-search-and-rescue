#ifndef DISASTER_RELIEF_GUI__DRONECAMERA_HH_
#define DISASTER_RELIEF_GUI__DRONECAMERA_HH_

#include <atomic>
#include <chrono>
#include <string>

#include <gz/common/MouseEvent.hh>
#include <gz/gui/Plugin.hh>
#include <gz/math/Vector2.hh>
#include <gz/math/Vector3.hh>
#include <gz/rendering/Camera.hh>

namespace disaster_relief_gui
{
/// Orbit camera for the Gazebo window that stays locked on the UAV.
///
/// The camera always looks at a focus point: the UAV while locked, a fixed point otherwise.
/// Wheel or right drag = zoom, left drag = orbit, F = lock / unlock, middle drag = pan (unlocked only).
/// Only F and the switch change the lock: no mouse movement can lose the UAV.
/// Replaces InteractiveViewControl, which ray-casts into the scene for every wheel step and
/// drag, and does not follow anything.
///
/// SDF: <target>model name</target> <distance> <yaw> <pitch> (radians; pitch is looking down)
class DroneCamera : public gz::gui::Plugin
{
  Q_OBJECT
  Q_PROPERTY(bool locked READ Locked WRITE SetLocked NOTIFY LockedChanged)

public:
  void LoadConfig(const tinyxml2::XMLElement *_pluginElem) override;
  bool Locked() const {return this->locked;}
  void SetLocked(bool _locked);

signals:
  void LockedChanged();

protected:
  bool eventFilter(QObject *_obj, QEvent *_event) override;

private:
  // Called on the render thread.
  void OnRender();
  void OnDrag(const gz::common::MouseEvent &_mouse);
  bool FindCamera();

  std::atomic<bool> locked{true};
  std::string target{"x500_relief_0"};
  gz::rendering::CameraPtr camera;

  // Where the user wants the camera, and the smoothed values actually shown.
  double distance{9.0}, yaw{0.6}, pitch{0.5};
  double shownDistance{9.0}, shownYaw{0.6}, shownPitch{0.5};
  gz::math::Vector3d focus{0, 0, 0.3}, shownFocus{0, 0, 0.3};
  bool started{false};

  bool dragging{false};
  gz::math::Vector2i lastPos;
  std::chrono::steady_clock::time_point lastRender;
};
}  // namespace disaster_relief_gui

#endif
