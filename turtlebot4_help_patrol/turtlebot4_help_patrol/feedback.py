#!/usr/bin/env python3
"""feedback: tells the person what the robot is doing (project plan 3.3).

  robot      Create 3 light ring (/cmd_lightring) and beeps (/cmd_audio) - same on the real
             TurtleBot 4 (standard and Lite); in Gazebo the topics exist but show nothing
  laptop     a spoken sentence (Linux `espeak-ng -v en`, macOS `say -v Samantha`; `tts:=false` to mute)
  RViz       a coloured sphere + text above the robot (/help/feedback_marker)
"""
import shutil
import subprocess

import rclpy
from builtin_interfaces.msg import Duration as DurationMsg
from help_patrol_msgs.msg import HelpEvent
from irobot_create_msgs.msg import AudioNote, AudioNoteVector, LedColor, LightringLeds
from rclpy.node import Node
from visualization_msgs.msg import Marker

COLORS = {"approaching": (255, 255, 255), "asking": (255, 180, 0), "ok": (0, 255, 0), "alert": (255, 0, 0),
          "acknowledged": (0, 80, 255), "timeout": (0, 80, 255), "lost": (120, 120, 120), "detected": (255, 255, 255),
          "dismissed": (120, 120, 120)}
SAY = {
    ("asking", "fallen"): "Hello, are you OK? If you are, please raise your hand.",
    ("asking", "sitting_floor"): "Hello, do you need help? If you are OK, please raise your hand.",
    ("asking", "call"): "I am here. Shall I call the staff? Raise your hand to confirm.",
    ("ok", None): "Thank you. I will continue my round.",
    ("alert", None): "I have called the staff. Please wait, help is coming.",
    ("alert", "call"): "I have called the staff for you.",
}
BEEPS = {"asking": [(880, 0.15), (0, 0.1), (880, 0.15)], "ok": [(660, 0.2), (990, 0.25)],
         "alert": [(1200, 0.25), (800, 0.25)] * 4}


class Feedback(Node):
    def __init__(self):
        super().__init__("feedback")
        self.tts = self.declare_parameter("tts", True).value
        self.voice = self.declare_parameter("voice", "").value
        self.say_cmd = self.tts_command() if self.tts else None
        if self.tts and self.say_cmd is None:
            self.get_logger().warn("no speech program (say / espeak-ng / espeak): voice off")
        self.pub_led = self.create_publisher(LightringLeds, "/cmd_lightring", 10)
        self.pub_audio = self.create_publisher(AudioNoteVector, "/cmd_audio", 10)
        self.pub_mk = self.create_publisher(Marker, "/help/feedback_marker", 10)
        self.create_subscription(HelpEvent, "/help/events", self.on_event, 10)
        self.blink, self.blink_on, self.color, self.label = False, True, None, ""
        self.create_timer(0.4, self.tick)
        self.say_proc = None
        self.release_timer = None

    def leds(self, rgb, override=True):
        m = LightringLeds()
        m.header.stamp = self.get_clock().now().to_msg()
        m.override_system = override
        m.leds = [LedColor(red=rgb[0], green=rgb[1], blue=rgb[2]) for _ in range(6)]
        self.pub_led.publish(m)

    def beep(self, notes):
        m = AudioNoteVector()
        m.header.stamp = self.get_clock().now().to_msg()
        for f, d in notes:
            n = AudioNote()
            n.frequency = int(f)
            n.max_runtime = DurationMsg(sec=int(d), nanosec=int((d % 1) * 1e9))
            m.notes.append(n)
        self.pub_audio.publish(m)

    def tts_command(self):
        """Speech program and an English voice: espeak-ng / espeak, or macOS `say`."""
        for prog, voice in (("espeak-ng", "en"), ("espeak", "en"), ("say", "Samantha")):
            path = shutil.which(prog)
            if path:
                return [path, "-v", self.voice or voice]
        return None

    def speak(self, text):
        if not (self.say_cmd and text):
            return
        if self.say_proc and self.say_proc.poll() is None:
            self.say_proc.terminate()
        self.say_proc = subprocess.Popen(self.say_cmd + [text], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def on_event(self, ev):
        self.color = COLORS.get(ev.state, (255, 255, 255))
        self.blink = ev.state in ("asking", "alert")
        self.label = f"{ev.state.upper()} #{ev.id} ({ev.kind})"
        self.leds(self.color)
        if ev.state in BEEPS:
            self.beep(BEEPS[ev.state])
        text = SAY.get((ev.state, ev.kind)) or SAY.get((ev.state, None))
        self.speak(text)
        if ev.state in ("ok", "acknowledged", "timeout", "lost", "dismissed"):
            # give the ring back to the robot after a moment (one-shot timer)
            if self.release_timer is None:
                self.release_timer = self.create_timer(3.0, self.release)

    def release(self):
        if self.release_timer is not None:
            self.release_timer.cancel()
            self.destroy_timer(self.release_timer)
            self.release_timer = None
        self.leds((0, 0, 0), override=False)
        self.color, self.blink, self.label = None, False, ""

    def tick(self):
        if self.color is None:
            return
        if self.blink:
            self.blink_on = not self.blink_on
            self.leds(self.color if self.blink_on else (0, 0, 0))
        m = Marker()
        m.header.frame_id = "base_link"
        m.ns, m.id, m.type = "feedback", 0, Marker.SPHERE
        m.pose.position.z = 0.55
        m.pose.orientation.w = 1.0
        m.scale.x = m.scale.y = m.scale.z = 0.22
        r, g, b = self.color
        on = (not self.blink) or self.blink_on
        m.color.r, m.color.g, m.color.b, m.color.a = r / 255, g / 255, b / 255, 0.95 if on else 0.25
        m.lifetime.sec = 1
        self.pub_mk.publish(m)
        t = Marker()
        t.header.frame_id = "base_link"
        t.ns, t.id, t.type = "feedback_text", 1, Marker.TEXT_VIEW_FACING
        t.pose.position.z = 0.85
        t.pose.orientation.w = 1.0
        t.scale.z = 0.2
        t.color.r = t.color.g = t.color.b = t.color.a = 1.0
        t.text = self.label
        t.lifetime.sec = 1
        self.pub_mk.publish(t)


def main():
    rclpy.init()
    node = Feedback()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
