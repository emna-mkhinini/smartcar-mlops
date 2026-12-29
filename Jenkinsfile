// Pipeline equivalent a .github/workflows/ci.yml
pipeline {
    agent any

    triggers {
        // Declenche par le webhook GitHub (POST /github-webhook/)
        githubPush()
    }

    options {
        timestamps()
        disableConcurrentBuilds()
    }

    stages {

        stage('Installer') {
            steps {
                sh 'python3 -m venv venv'
                sh 'venv/bin/pip install -r requirements.txt -r requirements-dev.txt'
            }
        }

        stage('Entrainer') {
            steps {
                sh 'venv/bin/python ci/entrainer_ci.py'
            }
        }

        stage('Tests') {
            steps {
                sh 'venv/bin/pytest -v --junitxml=rapport.xml'
            }
            post {
                always {
                    junit 'rapport.xml'
                }
            }
        }

        stage('Image Docker') {
            steps {
                sh 'docker build -f docker/Dockerfile -t smartcar-api:$BUILD_NUMBER .'
                sh 'python3 ci/tester_image.py smartcar-api:$BUILD_NUMBER'
            }
        }

        stage('Publier sur GHCR') {
            when { branch 'develop' }
            steps {
                // Le jeton est stocke dans Jenkins (Credentials), jamais ici
                withCredentials([usernamePassword(credentialsId: 'github-pat',
                                                  usernameVariable: 'GH_USER',
                                                  passwordVariable: 'GH_TOKEN')]) {
                    sh '''
                    echo "$GH_TOKEN" | docker login ghcr.io -u "$GH_USER" --password-stdin
                    IMAGE=ghcr.io/$(echo "$GH_USER" | tr A-Z a-z)/smartcar-api:jenkins-$BUILD_NUMBER
                    docker tag smartcar-api:$BUILD_NUMBER $IMAGE
                    docker push $IMAGE
                    '''
                }
            }
            post {
                always {
                    sh 'docker logout ghcr.io'
                }
            }
        }
    }

    post {
        success { echo 'Pipeline termine avec succes' }
        failure { echo "Pipeline en echec : ouvrir le journal de l'etape en rouge" }
    }
}
