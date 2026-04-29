
import os
import re
import shutil
import time

from django.http import JsonResponse
from django.views.decorators.csrf import csrf_exempt
from django.conf import settings
from django.utils import timezone
from django.http import HttpResponse
import subprocess

import hashlib

from rest_framework import viewsets, status, permissions
from rest_framework.response import Response
from rest_framework.decorators import action

from Crack_integration import settings
from .models import InspectionRecord #导入models 类
from .serializers import InspectionRecordSerializer #导入自己定义的序列化包和函数

class InspectionRecordViewSet(viewsets.ModelViewSet):
    queryset = InspectionRecord.objects.all()
    serializer_class = InspectionRecordSerializer


    # 新增图片缓存目录路径
    IMAGE_CACHE_DIR = os.path.join(settings.BASE_DIR, "static", "images")

    def create(self, request, *args, **kwargs):
        # 处理单条创建
        if not isinstance(request.data, list):
            data = request.data.copy()
            location_code = data.get('location_code', 'unknown')
            today = timezone.now().date()
            # 检查是否已存在相同 location_code 的记录
            try:
                # 查找位置编码相同且创建日期相同的记录
                existing_record = InspectionRecord.objects.get(
                    location_code=location_code,
                    created_at__date=today
                )
                # 存在相同位置编码且同一天创建的记录，执行更新操作
                return self._update_existing_record(existing_record, data, request)
            except InspectionRecord.DoesNotExist:
                # 没有找到符合条件的记录，执行创建操作
                return self._create_new_record(data, request, *args, **kwargs)
            except InspectionRecord.MultipleObjectsReturned:
                # 如果有多个匹配记录，取最新的一条进行更新
                existing_record = InspectionRecord.objects.filter(
                    location_code=location_code,
                    created_at__date=today
                ).order_by('-created_at').first()
                return self._update_existing_record(existing_record, data, request)

        # 批量创建逻辑保持不变
        try:
            response = super().create(request, *args, **kwargs)
        except Exception as e:
            print(f"创建记录时发生错误: {str(e)}")
            return Response(
                {"error": "数据库提交失败"},
                status=status.HTTP_500_INTERNAL_SERVER_ERROR
            )
        # self._clear_image_cache() 自动清理缓存代码部分
        return response

    # def _update_existing_record(self, instance, data, request):
    #     """更新已存在的记录"""
    #     # 备份旧图片路径（用于后续删除）
    #     old_image = instance.image if 'image_url' in data else None
    #     old_image_backbone = instance.image_backbone if 'image_backbone_url' in data else None
    #     old_image_depth = instance.image_depth if 'image_depth_url' in data else None  # 新增深度图备份
    #     # 处理图片字段
    #     processed_data, error = self._process_image_fields(data, instance.location_code)
    #     if error:
    #         return Response(error, status=status.HTTP_400_BAD_REQUEST)
    #
    #     # 更新记录
    #     serializer = self.get_serializer(instance, data=processed_data, partial=True)
    #     serializer.is_valid(raise_exception=True)
    #     self.perform_update(serializer)
    #
    #     # 删除被替换的旧图片
    #     if old_image and os.path.exists(old_image):
    #         try:
    #             os.remove(old_image)
    #             print(f"已删除旧主图片: {old_image}")
    #         except Exception as e:
    #             print(f"删除旧主图片失败: {str(e)}")
    #
    #     if old_image_backbone and os.path.exists(old_image_backbone):
    #         try:
    #             os.remove(old_image_backbone)
    #             print(f"已删除旧裂纹图片: {old_image_backbone}")
    #         except Exception as e:
    #             print(f"删除旧裂纹图片失败: {str(e)}")
    #
    #     if old_image_depth and os.path.exists(old_image_depth):
    #         try:
    #             os.remove(old_image_depth)
    #             print(f"已删除旧深度图: {old_image_depth}")
    #         except Exception as e:
    #             print(f"删除旧深度图失败: {str(e)}")
    #
    #     # 清空缓存
    #     self._clear_image_cache()
    #     return Response(serializer.data, status=status.HTTP_200_OK)
    def _update_existing_record(self, instance, data, request):
        """更新已存在的记录 - 现在会删除整个位置编码文件夹并重新创建"""
        # 获取位置编码和安全处理后的位置编码
        location_code = instance.location_code
        safe_location_code = re.sub(r'[^a-zA-Z0-9_-]', '_', location_code)

        # 获取旧图片路径（用于后续删除）
        old_image_paths = []
        if instance.image:
            old_image_paths.append(instance.image)
        if instance.image_backbone:
            old_image_paths.append(instance.image_backbone)
        if instance.image_depth:
            old_image_paths.append(instance.image_depth)

        # 获取位置编码文件夹路径
        if instance.image:
            image_dir = os.path.dirname(instance.image)
            # 获取位置编码文件夹的父目录（日期目录）
            parent_dir = os.path.dirname(image_dir)
            location_dir = os.path.join(parent_dir, safe_location_code)

            # 安全验证：确保目录在MEDIA_ROOT下
            if location_dir.startswith(settings.MEDIA_ROOT):
                try:
                    # 删除整个位置编码文件夹
                    if os.path.exists(location_dir):
                        shutil.rmtree(location_dir)
                        print(f"已删除位置编码文件夹: {location_dir}")
                except Exception as e:
                    print(f"删除位置编码文件夹失败: {str(e)}")

        # 处理图片字段 - 这会创建新的位置编码文件夹
        processed_data, error = self._process_image_fields(data, location_code)
        if error:
            return Response(error, status=status.HTTP_400_BAD_REQUEST)

        # 更新记录
        serializer = self.get_serializer(instance, data=processed_data, partial=True)
        serializer.is_valid(raise_exception=True)
        self.perform_update(serializer)

        # 清空缓存
        # self._clear_image_cache() 自动清理缓存部分
        return Response(serializer.data, status=status.HTTP_200_OK)

    def _create_new_record(self, data, request, *args, **kwargs):
        """创建新记录"""
        processed_data, error = self._process_image_fields(data, data.get('location_code', 'unknown'))
        if error:
            return Response(error, status=status.HTTP_400_BAD_REQUEST)

        # 更新请求数据
        request._full_data = processed_data
        try:
            response = super().create(request, *args, **kwargs)
        except Exception as e:
            print(f"创建记录时发生错误: {str(e)}")
            return Response(
                {"error": "数据库提交失败"},
                status=status.HTTP_500_INTERNAL_SERVER_ERROR
            )
        # self._clear_image_cache() 自动清理缓存代码部分
        return response


    def _process_image_fields(self, data, location_code):
        """处理图片字段的通用方法"""
        safe_location_code = re.sub(r'[^a-zA-Z0-9_-]', '_', location_code)

        def process_single_image(field_url, target_field):
            url = data.get(field_url)
            if not url:
                return None

            filename = os.path.basename(url)
            if not filename:
                return {"error": f"无效的{field_url}格式"}
            # 移除可能存在的查询参数
            filename = filename.split('?')[0]
            # 在静态目录中查找文件
            found_path = None
            for static_dir in settings.STATICFILES_DIRS:
                candidate_path = os.path.join(static_dir, 'images', filename)
                if os.path.exists(candidate_path):
                    found_path = candidate_path
                    break

            if not found_path:
                return {"error": f"图片文件 {filename} 不存在于静态目录"}

            # 获取文件数字后缀
            suffix_match = re.search(r'(\d+)\.\w+$', filename)
            suffix = suffix_match.group(1) if suffix_match else ""

            # 生成新文件名：位置编码_原文件名
            # new_filename = f"{safe_location_code}_{filename}"
            new_filename = filename
            # 按日期分目录存储
            now = timezone.now()
            date_path = now.strftime("inspections/%Y/%m/%d")
            media_dir = os.path.join(settings.MEDIA_ROOT, date_path, safe_location_code)
            os.makedirs(media_dir, exist_ok=True)
            media_path = os.path.join(media_dir, new_filename)

            try:
                shutil.copy(found_path, media_path)
            except IOError as e:
                return {"error": f"文件保存失败: {str(e)}"}

            # 保存其他相同数字后缀的文件
            if suffix:
                self._copy_related_files(
                    os.path.dirname(found_path),  # 源目录
                    suffix,  # 数字后缀
                    media_dir,  # 目标目录
                    safe_location_code  # 位置编码前缀
                )

            # 更新数据字段
            absolute_path = os.path.join(settings.MEDIA_ROOT, date_path, safe_location_code, new_filename)
            data[target_field] = absolute_path
            del data[field_url]
            return None

        # 处理图片字段
        if 'image_url' in data:
            error = process_single_image('image_url', 'image')
            if error:
                return None, error

        if 'image_backbone_url' in data:
            error = process_single_image('image_backbone_url', 'image_backbone')
            if error:
                return None, error

        # 新增深度图处理
        if 'image_depth_url' in data:
            error = process_single_image('image_depth_url', 'image_depth')
            if error:
                return None, error


        return data, None

    def _copy_related_files(self, source_dir, suffix, target_dir, prefix):
        """复制文件名中包含相同数字后缀的相关文件"""
        try:
            # 确保源目录存在
            if not os.path.exists(source_dir):
                print(f"源目录不存在: {source_dir}")
                return

            # 获取所有匹配的文件
            pattern = re.compile(rf'.*{suffix}\.\w+$')
            matching_files = [
                f for f in os.listdir(source_dir)
                if pattern.match(f) and os.path.isfile(os.path.join(source_dir, f))
            ]

            # 复制匹配的文件
            for filename in matching_files:
                source_path = os.path.join(source_dir, filename)
                #new_filename = f"{prefix}_{filename}"
                new_filename = filename
                target_path = os.path.join(target_dir, new_filename)

                # 如果文件已存在，跳过复制
                if os.path.exists(target_path):
                    print(f"文件已存在，跳过复制: {target_path}")
                    continue

                try:
                    shutil.copy2(source_path, target_path)
                    print(f"复制相关文件: {source_path} -> {target_path}")
                except Exception as e:
                    print(f"复制相关文件失败: {source_path} -> {target_path}, 错误: {str(e)}")

            return True

        except Exception as e:
            print(f"复制相关文件时出错: {str(e)}")
            return False

    @action(detail=False, methods=['POST'])
    def _clear_image_cache(self,request,*args,**kwargs):
        """清空图片缓存目录的私有方法"""
        try:
            # 安全验证：确保操作的是指定缓存目录
            if not self.IMAGE_CACHE_DIR.endswith("static/images"):
                raise ValueError("非法目录操作")

            # 删除目录下所有文件
            for filename in os.listdir(self.IMAGE_CACHE_DIR):
                file_path = os.path.join(self.IMAGE_CACHE_DIR, filename)
                if os.path.isfile(file_path) and filename.lower().endswith(('.png', '.jpg', '.jpeg', 'txt', 'csv')):
                    os.remove(file_path)
                    print(f"已删除缓存文件: {file_path}")

            # 可选：记录清理日志
            # logger.info(f"成功清空图片缓存目录：{self.IMAGE_CACHE_DIR}")
            return Response(
                {
                    "message": f"已清空所有记录",
                },
                status=status.HTTP_200_OK
            )

        except Exception as e:
            # 处理异常但不中断主流程
            print(f"清理缓存失败: {str(e)}")
            # logger.error(f"图片缓存清理失败: {str(e)}")




    # 优化批量创建性能
    def perform_create(self, serializer):
        if isinstance(serializer.validated_data, list):
            InspectionRecord.objects.bulk_create(
                [InspectionRecord(**item) for item in serializer.validated_data]
            )
        else:
            serializer.save()


    def get_queryset(self):
        queryset = super().get_queryset()  # 获取默认查询集，得到 queryset 对象，使用查询集
        location_code = self.request.query_params.get("location_code")  # query_params 获取 URL 上的参数
        date_str = self.request.query_params.get("date")  # 新增日期过滤

        if location_code:
            queryset = queryset.filter(location_code__icontains=location_code)

        # 添加按日期过滤
        if date_str:
            try:
                # 尝试解析日期格式 YYYY-MM-DD
                target_date = timezone.datetime.strptime(date_str, "%Y-%m-%d").date()
                queryset = queryset.filter(created_at__date=target_date)
            except ValueError:
                # 如果日期格式无效，返回空查询集
                queryset = queryset.none()
        return queryset

    # 在InspectionRecordViewSet类中添加以下方法

    @action(detail=True, methods=["DELETE", "POST"])
    def safe_delete(self, request, pk=None):
        """删除单条记录及其关联图片和位置编码文件夹"""
        record = self.get_object()
        location_code = record.location_code

        # 安全清理位置编码
        safe_location_code = re.sub(r'[^a-zA-Z0-9_-]', '_', location_code)


        # 删除位置编码对应的整个文件夹
        try:
            # 获取图片所在的日期目录路径
            if record.image:
                image_dir = os.path.dirname(record.image)

                # 获取位置编码文件夹的路径
                location_dir = os.path.dirname(image_dir)
                location_code_dir = os.path.join(location_dir, safe_location_code)

                # 检查是否是预期的目录结构（防止误删）
                expected_prefix = os.path.join(settings.MEDIA_ROOT, "inspections")
                if location_code_dir.startswith(expected_prefix):
                    # 删除整个位置编码文件夹
                    if os.path.exists(location_code_dir):
                        shutil.rmtree(location_code_dir)
                        print(f"已删除位置编码文件夹: {location_code_dir}")
                    else:
                        print(f"位置编码文件夹不存在: {location_code_dir}")
                else:
                    print(f"安全限制：跳过删除非标准目录 {location_code_dir}")

        except Exception as e:
            print(f"删除位置编码文件夹时出错: {str(e)}")

        # 删除数据库记录
        record.delete()
        return Response(
            {"message": "记录、相关图片及位置编码文件夹已成功删除"},
            status=status.HTTP_204_NO_CONTENT
        )
    # 5. 清空所有记录及其图片（需确认）
    @action(detail=False, methods=["delete","GET"])
    def clear_all(self, request):
        """清空所有记录及其关联图片（仅管理员可用）"""

        try:
            # 获取所有记录
            all_records = InspectionRecord.objects.all()
            deleted_files = 0

            # 删除所有关联的图片文件
            for record in all_records:
                try:
                    # 删除主图片
                    if record.image and os.path.exists(record.image):
                        os.remove(record.image)
                        deleted_files += 1

                    # 删除裂纹图片
                    if record.image_backbone and os.path.exists(record.image_backbone):
                        os.remove(record.image_backbone)
                        deleted_files += 1
                except Exception as e:
                    # 继续处理其他文件
                    print(f"删除图片文件时出错（ID {record.id}）: {str(e)}")

            # 删除所有数据库记录
            count = all_records.count()
            all_records.delete()

            return Response(
                {
                    "message": f"已清空所有记录，共删除{count}条数据和{deleted_files}个图片文件",
                    "deleted_records": count,
                    "deleted_files": deleted_files
                },
                status=status.HTTP_200_OK
            )
        except Exception as e:
            return Response(
                {"error": f"清空失败: {str(e)}"},
                status=status.HTTP_500_INTERNAL_SERVER_ERROR
            )


#若要改成  python manage.py runserver 自启动时可以启用apps和__init__中的代码 然后注释掉以下代码
def run_demo_script(request):
        # 获取项目根目录路径
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    try:
            # 使用 subprocess 执行脚本
        print("程序执行")
        result = subprocess.run(
            ['python', os.path.join(BASE_DIR, 'demo.py')],
            check=True,
            # capture_output=True,
            # text=True
        )
        output = f"Script executed successfully:\n{result.stdout}"
    except subprocess.CalledProcessError as e:
        output = f"Error occurred:\n{e.stderr}"
    except Exception as e:
        output = f"Unexpected error: {str(e)}"

    return HttpResponse(output, content_type='text/plain')


@csrf_exempt
def copy_images(request):
    if request.method == "POST":
        try:
            # 定义源文件和目标目录
            source_dir = os.path.join("Test_data", "HH")
            target_dir = os.path.join(settings.BASE_DIR, "static", "images")
            files_to_copy = ["color.png", "backbone.png", "seg.png","depth.png", "line_point.png", "detection_results.txt", "trans_depth_data.csv", "crack_point.txt"]

            # 创建目标目录（如果不存在）
            os.makedirs(target_dir, exist_ok=True)

            # 扫描目标目录，找到当前最大批次号
            max_batch = 0
            pattern = re.compile(r'_(\d+)\.\w+$')  # 匹配文件名末尾的数字批次号
            for filename in os.listdir(target_dir):
                match = pattern.search(filename)
                if match:
                    batch_num = int(match.group(1))
                    max_batch = max(max_batch, batch_num)

            # 使用同一个新批次号
            new_batch = max_batch + 1

            results = {}
            new_images = []

            for filename in files_to_copy:
                # 分离文件名和扩展名
                base, ext = os.path.splitext(filename)

                # 保持原始文件名，只在后面添加批次号
                new_name = f"{base}_{new_batch}{ext}"

                src = os.path.join(source_dir, filename)
                dst = os.path.join(target_dir, new_name)

                # 处理文件复制
                file_info = {
                    "original_name": filename,
                    "new_name": new_name,
                    "path": f"{settings.STATIC_URL}images/{new_name}",
                    "status": "success"
                }

                if not os.path.exists(src):
                    results[filename] = "源文件不存在"
                    file_info["status"] = "error"
                    file_info["error"] = "源文件不存在"
                    new_images.append(file_info)
                    continue

                try:
                    shutil.copy2(src, dst)
                    results[filename] = "复制成功"
                    new_images.append(file_info)
                except Exception as e:
                    results[filename] = f"复制失败: {str(e)}"
                    file_info["status"] = "error"
                    file_info["error"] = str(e)
                    new_images.append(file_info)


                time.sleep(0.05)  # 小延迟确保文件系统更新

            # 复制完成后清空源文件夹
            deleted_files = []
            for filename in os.listdir(source_dir):
                file_path = os.path.join(source_dir, filename)
                try:
                    if os.path.isfile(file_path) and filename.lower().endswith(('.png', '.jpg', '.jpeg', 'txt')):
                        os.remove(file_path)
                        deleted_files.append(filename)
                        print(f"已删除源文件: {file_path}")
                except Exception as e:
                    print(f"删除源文件失败 {file_path}: {str(e)}")
                    # 记录删除失败的文件
                    if filename not in results:
                        results[filename] = f"复制后删除失败: {str(e)}"

            return JsonResponse({
                "status": "success",
                "results": results,
                "new_images": new_images,
                "target_dir": target_dir,
                "batch_num": new_batch,  # 返回批次号
                "deleted_source_files": deleted_files  # 返回已删除的源文件列表
            })

        except Exception as e:
            return JsonResponse({
                "status": "error",
                "message": str(e)
            }, status=500)

    return JsonResponse({
        "status": "error",
        "message": "只支持POST请求"
    }, status=405)

# @csrf_exempt
# def copy_images(request):
#     if request.method == "POST":
#         try:
#             # 定义源文件和目标目录
#             source_dir = os.path.join("Test_data", "HH")
#             target_dir = os.path.join(settings.BASE_DIR, "static", "images")
#             files_to_copy = ["color.png", "backbone.png"]
#
#             # 创建目标目录（如果不存在）
#             os.makedirs(target_dir, exist_ok=True)
#
#             # 扫描目标目录，找到当前最大编号
#             max_num = 0
#             pattern = re.compile(r'^image_(\d+)\.png$')
#             for filename in os.listdir(target_dir):
#                 match = pattern.match(filename)
#                 if match:
#                     num = int(match.group(1))
#                     max_num = max(max_num, num)
#             next_num = max_num + 1  # 下一个起始编号
#
#             results = {}
#             new_images = []
#             current_num = next_num
#
#             for filename in files_to_copy:
#                 new_name = f"image_{current_num}.png"
#                 current_num += 1  # 无论成功与否，编号递增
#
#                 src = os.path.join(source_dir, filename)
#                 dst = os.path.join(target_dir, new_name)
#
#                 # 处理文件复制
#                 file_info = {
#                     "original_name": filename,
#                     "new_name": new_name,
#                     "path": f"{settings.STATIC_URL}images/{new_name}",
#                     "status": "success"
#                 }
#
#                 if not os.path.exists(src):
#                     results[filename] = "源文件不存在"
#                     file_info["status"] = "error"
#                     file_info["error"] = "源文件不存在"
#                     new_images.append(file_info)
#                     continue
#
#                 try:
#                     shutil.copy2(src, dst)
#                     results[filename] = "复制成功"
#                     new_images.append(file_info)
#                 except Exception as e:
#                     results[filename] = f"复制失败: {str(e)}"
#                     file_info["status"] = "error"
#                     file_info["error"] = str(e)
#                     new_images.append(file_info)
#
#             return JsonResponse({
#                 "status": "success",
#                 "results": results,
#                 "new_images": new_images,
#                 "target_dir": target_dir
#             })
#
#         except Exception as e:
#             return JsonResponse({
#                 "status": "error",
#                 "message": str(e)
#             }, status=500)
#
#     return JsonResponse({
#         "status": "error",
#         "message": "只支持POST请求"
#     }, status=405)


