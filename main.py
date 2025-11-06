from ultralytics import YOLO
import cv2
import time


# ========== 检测类别配置 ==========
# COCO 数据集的类别列表（YOLOv11 默认训练集）
COCO_CLASSES = {
    0: 'person', 1: 'bicycle', 2: 'car', 3: 'motorcycle', 4: 'airplane',
    5: 'bus', 6: 'train', 7: 'truck', 8: 'boat', 9: 'traffic light',
    10: 'fire hydrant', 11: 'stop sign', 12: 'parking meter', 13: 'bench', 14: 'bird',
    15: 'cat', 16: 'dog', 17: 'horse', 18: 'sheep', 19: 'cow',
    20: 'elephant', 21: 'bear', 22: 'zebra', 23: 'giraffe', 24: 'backpack',
    25: 'umbrella', 26: 'handbag', 27: 'tie', 28: 'suitcase', 29: 'frisbee',
    30: 'skis', 31: 'snowboard', 32: 'sports ball', 33: 'kite', 34: 'baseball bat',
    35: 'baseball glove', 36: 'skateboard', 37: 'surfboard', 38: 'tennis racket', 39: 'bottle',
    40: 'wine glass', 41: 'cup', 42: 'fork', 43: 'knife', 44: 'spoon',
    45: 'bowl', 46: 'banana', 47: 'apple', 48: 'sandwich', 49: 'orange',
    50: 'broccoli', 51: 'carrot', 52: 'hot dog', 53: 'pizza', 54: 'donut',
    55: 'cake', 56: 'chair', 57: 'couch', 58: 'potted plant', 59: 'bed',
    60: 'dining table', 61: 'toilet', 62: 'tv', 63: 'laptop', 64: 'mouse',
    65: 'remote', 66: 'keyboard', 67: 'cell phone', 68: 'microwave', 69: 'oven',
    70: 'toaster', 71: 'sink', 72: 'refrigerator', 73: 'book', 74: 'clock',
    75: 'vase', 76: 'scissors', 77: 'teddy bear', 78: 'hair drier', 79: 'toothbrush'
}


def get_class_ids(class_names):
    """
    根据类别名称获取类别ID列表
    
    参数:
        class_names: 类别名称列表，例如 ['person', 'car', 'dog']
    
    返回:
        类别ID列表，例如 [0, 2, 16]
    """
    class_ids = []
    for name in class_names:
        for cls_id, cls_name in COCO_CLASSES.items():
            if cls_name.lower() == name.lower():
                class_ids.append(cls_id)
                break
    return class_ids


def print_available_classes():
    """打印所有可用的检测类别"""
    print("\n📋 YOLOv11 支持的所有类别（COCO 数据集）：")
    print("=" * 70)
    for i in range(0, len(COCO_CLASSES), 4):
        row = []
        for j in range(4):
            if i + j < len(COCO_CLASSES):
                cls_id = i + j
                row.append(f"{cls_id:2d}:{COCO_CLASSES[cls_id]:15s}")
        print("  ".join(row))
    print("=" * 70)
    print("\n💡 使用示例：")
    print("   只检测人: main_filtered(['person'])")
    print("   只检测交通工具: main_filtered(['car', 'bus', 'truck', 'motorcycle'])")
    print("   只检测动物: main_filtered(['cat', 'dog', 'bird'])\n")


def test_camera():
    """
    测试摄像头功能，不进行 YOLO 检测
    """
    print("🔍 正在检测可用的摄像头...")
    
    available_cameras = []
    
    # 测试前 5 个摄像头索引
    for i in range(5):
        cap = cv2.VideoCapture(i)
        if cap.isOpened():
            # 尝试读取一帧
            ret, frame = cap.read()
            if ret and frame is not None and frame.size > 0:
                width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                fps = int(cap.get(cv2.CAP_PROP_FPS))
                available_cameras.append({
                    'index': i,
                    'width': width,
                    'height': height,
                    'fps': fps
                })
                print(f"✅ 摄像头 {i}: 可用 - {width}x{height} @ {fps}fps")
            else:
                print(f"⚠️  摄像头 {i}: 已打开但无法读取画面")
            cap.release()
        else:
            print(f"❌ 摄像头 {i}: 不可用")
    
    if not available_cameras:
        print("\n❌ 没有找到可用的摄像头！")
        print("💡 建议：")
        print("   1. 检查摄像头是否正确连接")
        print("   2. 检查摄像头权限（ls -l /dev/video*）")
        print("   3. 将当前用户添加到 video 组：sudo usermod -a -G video $USER")
        print("   4. 检查是否有其他程序占用摄像头")
        return None
    
    print(f"\n✅ 共找到 {len(available_cameras)} 个可用摄像头")
    return available_cameras[0]['index']


def test_camera_display():
    """
    测试摄像头显示（不进行 YOLO 检测）
    """
    print("🔍 测试摄像头显示...")
    
    # 先测试可用摄像头
    camera_index = test_camera()
    
    if camera_index is None:
        return
    
    print(f"\n📹 使用摄像头 {camera_index} 进行测试...")
    cap = cv2.VideoCapture(camera_index)
    
    if not cap.isOpened():
        print("❌ 无法打开摄像头！")
        return
    
    print("✅ 摄像头已打开")
    print("💡 显示原始摄像头画面（无检测），按 'q' 退出\n")
    
    frame_count = 0
    
    while True:
        ret, frame = cap.read()
        
        if not ret or frame is None:
            print("❌ 无法读取帧")
            break
        
        frame_count += 1
        
        # 添加帧计数
        cv2.putText(
            frame,
            f"Frame: {frame_count}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2,
            cv2.LINE_AA
        )
        
        cv2.imshow("Camera Test (Press q to quit)", frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()
    print(f"✅ 测试完成，共处理 {frame_count} 帧")


def main():
    """
    实时显示检测结果 + 中心坐标（推荐 - 稳定版本）
    """
    print("🚀 正在启动 YOLOv11 实时检测...")
    
    # 加载 YOLO 模型
    print("📦 加载模型: yolo11n.pt")
    model = YOLO("yolo11n.pt")
    print("✅ 模型加载成功！")
    
    # 打开摄像头
    print("📹 正在打开摄像头...")
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("❌ 无法打开摄像头！")
        return
    
    # 获取摄像头信息
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    print(f"✅ 摄像头已打开！分辨率: {width}x{height}, FPS: {fps}")
    print("💡 按 'q' 键退出程序\n")
    
    frame_count = 0
    
    try:
        while cap.isOpened():
            # 读取一帧
            ret, frame = cap.read()
            
            if not ret or frame is None:
                print("⚠️  无法读取摄像头画面")
                break
            
            frame_count += 1
            
            # 对帧进行检测
            results = model(frame, verbose=False)
            
            # 获取带标注的图像（YOLO 自动绘制边界框）
            annotated_frame = results[0].plot()
            
            # 获取检测框并绘制中心点
            boxes = results[0].boxes
            
            # 如果检测到物体，打印信息
            if len(boxes) > 0:
                print(f"\n━━━━ 帧 {frame_count} ━━━━")
            
            for i, box in enumerate(boxes):
                # 获取边界框坐标 (x1, y1, x2, y2)
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                
                # 计算中心点坐标
                center_x = int((x1 + x2) / 2)
                center_y = int((y1 + y2) / 2)
                
                # 获取类别和置信度
                conf = float(box.conf[0])
                cls = int(box.cls[0])
                class_name = results[0].names[cls]
                
                # 计算边界框大小
                width = int(x2 - x1)
                height = int(y2 - y1)
                
                # 在终端打印详细信息
                print(f"  [{i+1}] {class_name:15s} | 置信度: {conf:.2%} | 中心: ({center_x:4d}, {center_y:4d}) | 大小: {width}x{height}")
                
                # 绘制中心点（红色圆点）
                cv2.circle(annotated_frame, (center_x, center_y), 5, (0, 0, 255), -1)
                
                # 添加坐标文本
                coord_text = f"({center_x}, {center_y})"
                
                # 计算文本大小以添加背景
                (text_width, text_height), _ = cv2.getTextSize(
                    coord_text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1
                )
                
                # 绘制文本背景（黑色）
                cv2.rectangle(
                    annotated_frame,
                    (center_x - 5, center_y - text_height - 10),
                    (center_x + text_width + 5, center_y - 5),
                    (0, 0, 0),
                    -1
                )
                
                # 绘制坐标文本（白色）
                cv2.putText(
                    annotated_frame,
                    coord_text,
                    (center_x, center_y - 8),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA
                )
            
            # 添加帧计数和物体数量信息
            info_text = f"Frame: {frame_count} | Objects: {len(boxes)}"
            cv2.putText(
                annotated_frame,
                info_text,
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2,
                cv2.LINE_AA
            )
            
            # 显示帧（注意：窗口标题必须使用英文！）
            cv2.imshow("YOLOv11 Detection with Center Points", annotated_frame)
            
            # 按 'q' 键退出
            if cv2.waitKey(1) & 0xFF == ord('q'):
                print(f"\n👋 用户退出程序")
                break
                
    except KeyboardInterrupt:
        print("\n⚠️  程序被中断")
    except Exception as e:
        print(f"\n❌ 发生错误: {e}")
    finally:
        # 正确释放资源
        cap.release()
        cv2.destroyAllWindows()
        print(f"📊 总共处理了 {frame_count} 帧")
        print("✅ 程序已退出")


def main_filtered(target_classes=None):
    """
    实时显示检测结果 + 中心坐标 - 只检测指定类别
    
    参数:
        target_classes: 要检测的类别列表，例如 ['person', 'car', 'dog']
                       如果为 None，显示所有可用类别
    
    示例:
        main_filtered(['person'])  # 只检测人
        main_filtered(['car', 'bus', 'truck'])  # 只检测车辆
        main_filtered(['cat', 'dog', 'bird'])  # 只检测动物
    """
    # 如果没有指定类别，显示所有可用类别
    if target_classes is None:
        print_available_classes()
        return
    
    print(f"🎯 过滤模式：只检测 {target_classes}")
    
    # 获取类别ID
    class_ids = get_class_ids(target_classes)
    
    if not class_ids:
        print("❌ 未找到有效的类别！请检查类别名称。")
        print("💡 可以运行 main_filtered() 查看所有可用类别")
        return
    
    print(f"✅ 类别ID: {class_ids}")
    print("🚀 正在启动 YOLOv11 实时检测...")
    
    # 加载 YOLO 模型
    print("📦 加载模型: yolo11n.pt")
    model = YOLO("yolo11n.pt")
    print("✅ 模型加载成功！")
    
    # 打开摄像头
    print("📹 正在打开摄像头...")
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("❌ 无法打开摄像头！")
        return
    
    # 获取摄像头信息
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    print(f"✅ 摄像头已打开！分辨率: {width}x{height}, FPS: {fps}")
    print("💡 按 'q' 键退出程序\n")
    
    frame_count = 0
    
    try:
        while cap.isOpened():
            # 读取一帧
            ret, frame = cap.read()
            
            if not ret or frame is None:
                print("⚠️  无法读取摄像头画面")
                break
            
            frame_count += 1
            
            # 对帧进行检测，只检测指定类别
            results = model(frame, classes=class_ids, verbose=False)
            
            # 获取带标注的图像（YOLO 自动绘制边界框）
            annotated_frame = results[0].plot()
            
            # 获取检测框并绘制中心点
            boxes = results[0].boxes
            
            # 如果检测到物体，打印信息
            if len(boxes) > 0:
                print(f"\n━━━━ 帧 {frame_count} ━━━━")
            
            for i, box in enumerate(boxes):
                # 获取边界框坐标 (x1, y1, x2, y2)
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                
                # 计算中心点坐标
                center_x = int((x1 + x2) / 2)
                center_y = int((y1 + y2) / 2)
                
                # 获取类别和置信度
                conf = float(box.conf[0])
                cls = int(box.cls[0])
                class_name = results[0].names[cls]
                
                # 计算边界框大小
                width = int(x2 - x1)
                height = int(y2 - y1)
                
                # 在终端打印详细信息
                print(f"  [{i+1}] {class_name:15s} | 置信度: {conf:.2%} | 中心: ({center_x:4d}, {center_y:4d}) | 大小: {width}x{height}")
                
                # 绘制中心点（红色圆点）
                cv2.circle(annotated_frame, (center_x, center_y), 5, (0, 0, 255), -1)
                
                # 添加坐标文本
                coord_text = f"({center_x}, {center_y})"
                
                # 计算文本大小以添加背景
                (text_width, text_height), _ = cv2.getTextSize(
                    coord_text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1
                )
                
                # 绘制文本背景（黑色）
                cv2.rectangle(
                    annotated_frame,
                    (center_x - 5, center_y - text_height - 10),
                    (center_x + text_width + 5, center_y - 5),
                    (0, 0, 0),
                    -1
                )
                
                # 绘制坐标文本（白色）
                cv2.putText(
                    annotated_frame,
                    coord_text,
                    (center_x, center_y - 8),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA
                )
            
            # 添加帧计数和物体数量信息
            filter_info = f"Filter: {', '.join(target_classes)}"
            info_text = f"Frame: {frame_count} | Objects: {len(boxes)}"
            
            # 显示过滤信息
            cv2.putText(
                annotated_frame,
                filter_info,
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 165, 0),  # 橙色
                2,
                cv2.LINE_AA
            )
            
            # 显示帧计数和物体数量
            cv2.putText(
                annotated_frame,
                info_text,
                (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2,
                cv2.LINE_AA
            )
            
            # 显示帧
            cv2.imshow("YOLOv11 Filtered Detection", annotated_frame)
            
            # 按 'q' 键退出
            if cv2.waitKey(1) & 0xFF == ord('q'):
                print(f"\n👋 用户退出程序")
                break
                
    except KeyboardInterrupt:
        print("\n⚠️  程序被中断")
    except Exception as e:
        print(f"\n❌ 发生错误: {e}")
    finally:
        # 正确释放资源
        cap.release()
        cv2.destroyAllWindows()
        print(f"📊 总共处理了 {frame_count} 帧")
        print("✅ 程序已退出")


def main_simple():
    """
    实时显示检测结果（简单版本，无中心点）
    """
    print("🚀 正在启动 YOLOv11 实时检测...")
    
    # 加载 YOLO 模型
    print("📦 加载模型: yolo11n.pt")
    model = YOLO("yolo11n.pt")
    print("✅ 模型加载成功！")
    
    # 打开摄像头
    print("📹 正在打开摄像头...")
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("❌ 无法打开摄像头！")
        return
    
    print("✅ 摄像头已打开！")
    print("💡 按 'q' 键退出程序\n")
    
    frame_count = 0
    
    try:
        while cap.isOpened():
            ret, frame = cap.read()
            
            if not ret or frame is None:
                print("⚠️  无法读取摄像头画面")
                break
            
            frame_count += 1
            
            # 对帧进行检测
            results = model(frame, verbose=False)
            
            # 获取带标注的图像（YOLO 自动绘制边界框）
            annotated_frame = results[0].plot()
            
            # 显示帧（注意：窗口标题必须使用英文！）
            cv2.imshow("YOLOv11 Detection", annotated_frame)
            
            # 按 'q' 键退出
            if cv2.waitKey(1) & 0xFF == ord('q'):
                print(f"\n👋 用户退出程序")
                break
                
    except KeyboardInterrupt:
        print("\n⚠️  程序被中断")
    except Exception as e:
        print(f"\n❌ 发生错误: {e}")
    finally:
        cap.release()
        cv2.destroyAllWindows()
        print(f"📊 总共处理了 {frame_count} 帧")
        print("✅ 程序已退出")


def main_headless():
    """
    无头环境：将检测结果保存为视频文件 - 带中心坐标
    """
    # 加载 YOLO 模型
    model = YOLO("yolo11n.pt")
    
    # 打开摄像头
    cap = cv2.VideoCapture(0)
    
    # 获取视频属性
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS)) or 30
    
    # 创建视频写入器
    output_file = "output_detection.mp4"
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_file, fourcc, fps, (frame_width, frame_height))
    
    print(f"📹 开始录制，检测结果将保存到: {output_file}")
    print("⏱️  录制 30 秒后自动停止（或按 Ctrl+C 提前停止）...")
    
    start_time = time.time()
    frame_count = 0
    max_duration = 30  # 最多录制 30 秒
    
    try:
        while cap.isOpened():
            success, frame = cap.read()
            
            if not success:
                print("⚠️  无法读取摄像头画面")
                break
            
            # 对帧进行检测
            results = model(frame, verbose=False)
            
            # 在帧上绘制检测结果
            annotated_frame = results[0].plot()
            
            # 获取检测框并绘制中心点
            boxes = results[0].boxes
            for box in boxes:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                center_x = int((x1 + x2) / 2)
                center_y = int((y1 + y2) / 2)
                
                # 绘制中心点
                cv2.circle(annotated_frame, (center_x, center_y), 5, (0, 0, 255), -1)
                
                # 添加坐标文本
                coord_text = f"({center_x}, {center_y})"
                (text_width, text_height), _ = cv2.getTextSize(
                    coord_text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1
                )
                cv2.rectangle(
                    annotated_frame,
                    (center_x - 5, center_y - text_height - 10),
                    (center_x + text_width + 5, center_y - 5),
                    (0, 0, 0),
                    -1
                )
                cv2.putText(
                    annotated_frame,
                    coord_text,
                    (center_x, center_y - 8),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA
                )
            
            # 写入视频文件
            out.write(annotated_frame)
            
            frame_count += 1
            elapsed_time = time.time() - start_time
            
            # 每秒打印一次进度
            if frame_count % fps == 0:
                print(f"⏱️  已录制: {int(elapsed_time)}秒, 帧数: {frame_count}")
            
            # 达到最大时长后退出
            if elapsed_time >= max_duration:
                print(f"✅ 达到最大录制时长 {max_duration} 秒，停止录制")
                break
                
    except KeyboardInterrupt:
        print("\n⚠️  用户中断录制")
    finally:
        # 释放资源
        cap.release()
        out.release()
        print(f"\n✅ 视频已保存到: {output_file}")
        print(f"📊 总共处理了 {frame_count} 帧，用时 {elapsed_time:.2f} 秒")


def main_with_custom_display():
    """
    另一种方式：更多自定义控制 - 带中心坐标和更多信息
    """
    model = YOLO("yolo11n.pt")
    
    # 打开摄像头
    cap = cv2.VideoCapture(0)
    
    # 设置摄像头参数（可选）
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    
    while cap.isOpened():
        # 读取一帧
        success, frame = cap.read()
        
        if success:
            # 对帧进行检测
            results = model(frame, verbose=False)
            
            # 在帧上绘制检测结果
            annotated_frame = results[0].plot()
            
            # 获取检测框并绘制中心点和坐标
            boxes = results[0].boxes
            for i, box in enumerate(boxes):
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                center_x = int((x1 + x2) / 2)
                center_y = int((y1 + y2) / 2)
                
                # 获取类别和置信度
                conf = float(box.conf[0])
                cls = int(box.cls[0])
                class_name = results[0].names[cls]
                
                # 绘制中心点（红色圆点）
                cv2.circle(annotated_frame, (center_x, center_y), 5, (0, 0, 255), -1)
                
                # 添加坐标文本
                coord_text = f"({center_x}, {center_y})"
                (text_width, text_height), _ = cv2.getTextSize(
                    coord_text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1
                )
                cv2.rectangle(
                    annotated_frame,
                    (center_x - 5, center_y - text_height - 10),
                    (center_x + text_width + 5, center_y - 5),
                    (0, 0, 0),
                    -1
                )
                cv2.putText(
                    annotated_frame,
                    coord_text,
                    (center_x, center_y - 8),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA
                )
                
                # 在控制台打印详细信息
                print(f"物体 {i+1}: {class_name} | 置信度: {conf:.2f} | 中心: ({center_x}, {center_y})")
            
            # 显示帧
            cv2.imshow("YOLOv11 Detection - Detailed Info", annotated_frame)
            
            # 按 'q' 键退出
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        else:
            break
    
    # 释放资源
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    # ========== 调试模式 ==========
    # 如果遇到摄像头问题，先取消注释下面两行进行测试
    # test_camera()  # 仅检测可用摄像头
    # test_camera_display()  # 测试摄像头显示（不进行 YOLO 检测）
    
    # ========== 查看所有可检测的类别 ==========
    # main_filtered()  # 显示所有可用的 80 个类别
    
    # ========== 正常运行模式 ==========
    # ⚠️ 重要提示：cv2.imshow() 窗口标题必须使用英文，否则可能黑屏！
    
    # 方法 1: 实时显示 + 中心坐标（检测所有物体）- 当前使用
    # main()
    
    # 方法 2: 过滤检测 - 只检测特定类别 ⭐ 新功能
    # main_filtered(['person'])  # 只检测人
    # main_filtered(['person', 'cup', 'cell phone'])  # 检测多个类别
    # main_filtered(['car', 'bus', 'truck', 'motorcycle'])  # 只检测车辆
    # main_filtered(['cat', 'dog', 'bird'])  # 只检测动物
    main_filtered(['laptop', 'mouse', 'keyboard', 'tv'])  # 只检测电子产品
    # main_filtered(['chair', 'couch', 'bed', 'dining table'])  # 只检测家具
    
    # 方法 3: 实时显示（简单版本，无中心点）
    # main_simple()
    
    # 方法 4: 无头环境 - 保存为视频文件
    # main_headless()
    
    # 方法 5: 更多自定义控制 + 控制台打印详细信息
    # main_with_custom_display()
