# yourapp/middleware.py 或 middleware/custom_middleware.py

class NoCacheStaticMiddleware:
    def __init__(self, get_response):
        self.get_response = get_response

    def __call__(self, request):
        # 处理请求
        response = self.get_response(request)

        # 为所有 /static/ 路径的请求添加禁止缓存头
        if request.path.startswith("/Test_data/HH/"):
            response["Cache-Control"] = "no-store, no-cache, must-revalidate"
            response["Pragma"] = "no-cache"
            response["Expires"] = "0"
        if request.path.startswith("/static/images/"):
            response["Cache-Control"] = "no-store, no-cache, must-revalidate"
            response["Pragma"] = "no-cache"
            response["Expires"] = "0"
        
        return response
