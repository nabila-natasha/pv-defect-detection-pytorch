> These steps were not run against AWS. The region and role name are examples; adapt them to your account.

# Deploying to AWS Lambda (container image + Function URL)

Flow: `Dockerfile.lambda` -> Amazon ECR -> Lambda function -> Function URL (public HTTPS endpoint).
Run everything from the Codespace terminal in the repo root. Never commit AWS keys.

## 0. Check access
```bash
aws --version
aws sts get-caller-identity          # must succeed
aws configure get region
docker --version
aws ecr describe-repositories        # empty list or a list = ECR is allowed
aws lambda list-functions            # empty list or a list = Lambda is allowed
```
If `aws` is missing:
```bash
curl -s "https://awscli.amazonaws.com/awscli-exe-linux-x86_64.zip" -o /tmp/awscliv2.zip
unzip -q /tmp/awscliv2.zip -d /tmp && sudo /tmp/aws/install
```

## 1. Variables
```bash
export AWS_REGION=us-east-1                       # use the region your lab allows
export ACCOUNT=$(aws sts get-caller-identity --query Account --output text)
export REPO=pv-defect-lambda
export IMAGE=$ACCOUNT.dkr.ecr.$AWS_REGION.amazonaws.com/$REPO:latest
export ROLE_ARN=arn:aws:iam::$ACCOUNT:role/LabRole   # lab accounts usually cannot create roles
```

## 2. Build and test the image locally
```bash
docker build --platform linux/amd64 --provenance=false -f Dockerfile.lambda -t $REPO:latest .
docker run --rm -p 9000:8080 $REPO:latest         # terminal 1
python test_lambda_local.py                       # terminal 2 (needs: bash download_data.sh)
```
`--provenance=false` matters: without it newer Docker adds metadata that Lambda rejects with
"image manifest, config or layer media type ... is not supported".

## 3. Push to ECR
```bash
aws ecr create-repository --repository-name $REPO --region $AWS_REGION
aws ecr get-login-password --region $AWS_REGION | docker login --username AWS --password-stdin $ACCOUNT.dkr.ecr.$AWS_REGION.amazonaws.com
docker tag $REPO:latest $IMAGE
docker push $IMAGE
```

## 4. Create the function
```bash
aws lambda create-function --function-name pv-defect --package-type Image \
  --code ImageUri=$IMAGE --role $ROLE_ARN --architectures x86_64 \
  --memory-size 2048 --timeout 60 --region $AWS_REGION
aws lambda wait function-active-v2 --function-name pv-defect --region $AWS_REGION
```

## 5. Public Function URL
```bash
aws lambda create-function-url-config --function-name pv-defect --auth-type NONE --region $AWS_REGION
aws lambda add-permission --function-name pv-defect --statement-id UrlPolicyInvokeURL \
  --action lambda:InvokeFunctionUrl --principal '*' --function-url-auth-type NONE --region $AWS_REGION
aws lambda add-permission --function-name pv-defect --statement-id UrlPolicyInvokeFunction \
  --action lambda:InvokeFunction --principal '*' --invoked-via-function-url --region $AWS_REGION
export URL=$(aws lambda get-function-url-config --function-name pv-defect --region $AWS_REGION --query FunctionUrl --output text)
echo $URL
```
Both permissions are needed; with only one, the URL returns 403.

## 6. Test
```bash
python test.py $URL        # the first request is slow (cold start), later ones are fast
```

## 7. Clean up (when you have your screenshots / video)
```bash
aws lambda delete-function-url-config --function-name pv-defect --region $AWS_REGION
aws lambda delete-function --function-name pv-defect --region $AWS_REGION
aws ecr delete-repository --repository-name $REPO --force --region $AWS_REGION
```
