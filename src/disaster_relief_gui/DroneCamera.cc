#include "DroneCamera.hh"

#include <algorithm>
#include <any>
#include <cmath>

#include <gz/gui/Application.hh>
#include <gz/gui/GuiEvents.hh>
#include <gz/gui/MainWindow.hh>
#include <gz/math/Pose3.hh>
#include <gz/plugin/Register.hh>
#include <gz/rendering/RenderingIface.hh>
#include <gz/rendering/Scene.hh>

namespace disaster_relief_gui
{
void DroneCamera::LoadConfig(const tinyxml2::XMLElement *_pluginElem)
{
  if (this->title.empty())
    this->title = "Drone camera";
  if (_pluginElem)
  {
    auto num = [&](const char *_name, double &_value)
    {
      if (auto e = _pluginElem->FirstChildElement(_name))
        e->QueryDoubleText(&_value);
    };
    num("distance", this->distance);
    num("yaw", this->yaw);
    num("pitch", this->pitch);
    auto e = _pluginElem->FirstChildElement("target");
    if (e && e->GetText())
      this->target = e->GetText();
  }
  this->shownDistance = this->distance;
  this->shownYaw = this->yaw;
  this->shownPitch = this->pitch;
  gz::gui::App()->findChild<gz::gui::MainWindow *>()->installEventFilter(this);
}

void DroneCamera::SetLocked(bool _locked)
{
  if (this->locked.exchange(_locked) != _locked)
    emit this->LockedChanged();
}

bool DroneCamera::eventFilter(QObject *_obj, QEvent *_event)
{
  using namespace gz::gui::events;  // NOLINT
  if (_event->type() == Render::kType)
  {
    this->OnRender();
  }
  else if (_event->type() == ScrollOnScene::kType)
  {
    const double step = static_cast<ScrollOnScene *>(_event)->Mouse().Scroll().Y();
    this->distance = std::clamp(this->distance * std::exp(0.22 * step), 1.2, 250.0);
  }
  else if (_event->type() == MousePressOnScene::kType)
  {
    this->lastPos = static_cast<MousePressOnScene *>(_event)->Mouse().Pos();
    this->dragging = true;
  }
  else if (_event->type() == DragOnScene::kType)
  {
    this->OnDrag(static_cast<DragOnScene *>(_event)->Mouse());
  }
  else if (_event->type() == KeyPressOnScene::kType)
  {
    if (static_cast<KeyPressOnScene *>(_event)->Key().Key() == Qt::Key_F)
      this->SetLocked(!this->locked);
  }
  return QObject::eventFilter(_obj, _event);
}

void DroneCamera::OnDrag(const gz::common::MouseEvent &_mouse)
{
  // Differences to the last position seen here: the 3D view merges mouse events between frames.
  const auto pos = _mouse.Pos();
  if (!this->dragging)
  {
    this->lastPos = pos;
    this->dragging = true;
  }
  const double dx = pos.X() - this->lastPos.X();
  const double dy = pos.Y() - this->lastPos.Y();
  this->lastPos = pos;
  if (_mouse.Buttons() & gz::common::MouseEvent::LEFT)
  {
    this->yaw -= 0.006 * dx;
    this->pitch = std::clamp(this->pitch + 0.006 * dy, -0.1, 1.55);
  }
  else if (_mouse.Buttons() & gz::common::MouseEvent::RIGHT)
  {
    // Same as Gazebo's own view control: drag up = closer.
    this->distance = std::clamp(this->distance * std::exp(0.008 * dy), 1.2, 250.0);
  }
  else if ((_mouse.Buttons() & gz::common::MouseEvent::MIDDLE) && !this->locked)
  {
    const double k = 0.0015 * this->distance;
    const double c = std::cos(this->yaw), s = std::sin(this->yaw);
    this->focus += gz::math::Vector3d(k * (c * dy + s * dx), k * (s * dy - c * dx), 0);
  }
}

bool DroneCamera::FindCamera()
{
  if (this->camera)
    return true;
  auto scene = gz::rendering::sceneFromFirstRenderEngine();
  if (!scene)
    return false;
  for (unsigned int i = 0; i < scene->SensorCount(); ++i)
  {
    auto cam = std::dynamic_pointer_cast<gz::rendering::Camera>(scene->SensorByIndex(i));
    if (!cam || !cam->HasUserData("user-camera"))
      continue;
    const auto data = cam->UserData("user-camera");
    if (auto user = std::get_if<bool>(&data); user && *user)
    {
      this->camera = cam;
      return true;
    }
  }
  return false;
}

void DroneCamera::OnRender()
{
  if (!this->FindCamera())
    return;
  const auto now = std::chrono::steady_clock::now();
  const double dt = std::min(0.2, std::chrono::duration<double>(now - this->lastRender).count());
  this->lastRender = now;

  bool found = false;
  if (this->locked)
  {
    // Looked up by name every frame, so a removed or re-created model is never a dangling pointer.
    if (auto node = this->camera->Scene()->NodeByName(this->target))
    {
      this->focus = node->WorldPosition() + gz::math::Vector3d(0, 0, 0.25);
      found = true;
    }
  }
  if (found && !this->started)
  {
    this->shownFocus = this->focus;
    this->started = true;
  }
  // Poses arrive at 30 Hz and wheel steps are coarse: ease towards them for a fluid picture.
  const double a = 1.0 - std::exp(-dt / 0.10);
  this->shownFocus += (this->focus - this->shownFocus) * a;
  this->shownDistance += (this->distance - this->shownDistance) * a;
  this->shownYaw += (this->yaw - this->shownYaw) * a;
  this->shownPitch += (this->pitch - this->shownPitch) * a;

  const gz::math::Quaterniond q(0, this->shownPitch, this->shownYaw);
  auto pos = this->shownFocus - q.RotateVector(gz::math::Vector3d::UnitX) * this->shownDistance;
  pos.Z() = std::max(pos.Z(), 0.15);  // never below the ground
  this->camera->SetWorldPose(gz::math::Pose3d(pos, q));
}
}  // namespace disaster_relief_gui

GZ_ADD_PLUGIN(disaster_relief_gui::DroneCamera, gz::gui::Plugin)
