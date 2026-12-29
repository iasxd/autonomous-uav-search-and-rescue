import QtQuick 2.9
import QtQuick.Controls 2.2
import QtQuick.Layouts 1.3

Rectangle {
  Layout.minimumWidth: 290
  Layout.minimumHeight: 76
  anchors.fill: parent
  color: "#cc20262b"
  radius: 4
  ColumnLayout {
    anchors.fill: parent
    anchors.margins: 6
    spacing: 0
    Switch {
      id: lock
      text: "Lock on drone (F)"
      checked: DroneCamera.locked
      onToggled: DroneCamera.locked = checked
      contentItem: Text {
        text: lock.text; color: "white"; font.pixelSize: 14
        leftPadding: lock.indicator.width + 8; verticalAlignment: Text.AlignVCenter
      }
    }
    Text {
      text: "Wheel / right drag: zoom    Left drag: orbit"
      color: "#c8d0d4"; font.pixelSize: 11
    }
  }
}
